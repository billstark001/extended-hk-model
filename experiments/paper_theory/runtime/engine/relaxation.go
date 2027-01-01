package main

import (
	"fmt"
	"sort"

	"gonum.org/v1/gonum/graph/simple"
	"smp/dynamics"
	"smp/model"
	"smp/simulation"
)

func validateRelaxation(t Task) error {
	r, o, stop := t.Request, t.Relaxation, t.MicroStopping
	if stop != nil {
		limit := 20000
		if o != nil {
			limit = 24000
		}
		if stop.Mode != "ehk_natural" || t.Kind != "micro_only" || r.Steps > limit {
			return fmt.Errorf("EHK natural stopping requires micro_only and at most %d completed updates", limit)
		}
		if stop.MinimumSteps < 0 || stop.MinimumSteps > r.Steps || (o == nil && stop.MinimumSteps != 0) {
			return fmt.Errorf("invalid natural stopping minimum")
		}
	}
	if o == nil {
		return nil
	}
	if r.RecordEvery != 1 || t.Network != "fixed" || t.RecordPolicy != "population" {
		return fmt.Errorf("relaxation requires every-step fixed degree population records")
	}
	switch t.Kind {
	case "micro_only":
		if o.Eligibility != "observed" || stop == nil || o.DetailSteps < 1 || o.DetailSteps > stop.MinimumSteps {
			return fmt.Errorf("observed lists require a complete microscopic detail window")
		}
	case "pair_only":
		if !t.Budgets || o.Eligibility == "" {
			return fmt.Errorf("relaxation predictions require explicit eligibility and energy budgets")
		}
	default:
		return fmt.Errorf("relaxation requires separate microscopic and predictive tasks")
	}
	return nil
}

// Each row describes the old lists on the update from step i to i+1.
// Histograms have degree+1 columns; cell fields have B columns and retain
// only the requested prefix. Expected losses include q/(N*k).
type relaxationSeries struct {
	Eligible        []int     `json:"eligible"`
	PositiveJ       []int     `json:"positive_j"`
	PositiveV       []int     `json:"positive_v"`
	ListExpected    []float64 `json:"list_expected"`
	JHistogram      []int     `json:"j_histogram"`
	MaxDisplacement []float64 `json:"max_displacement"`
	StableSteps     []int     `json:"stable_steps"`

	CellCount        []int     `json:"cell_count"`
	CellSumJ         []int     `json:"cell_sum_j"`
	CellSumJ2        []int     `json:"cell_sum_j2"`
	CellPositiveJ    []int     `json:"cell_positive_j"`
	CellPositiveV    []int     `json:"cell_positive_v"`
	CellEligible     []int     `json:"cell_eligible"`
	CellListExpected []float64 `json:"cell_list_expected"`
}

func (s *relaxationSeries) beginStep(degree int) {
	s.Eligible = append(s.Eligible, 0)
	s.PositiveJ = append(s.PositiveJ, 0)
	s.PositiveV = append(s.PositiveV, 0)
	s.ListExpected = append(s.ListExpected, 0)
	s.JHistogram = append(s.JHistogram, make([]int, degree+1)...)
}

func observeRelaxation(t Task, scenario *simulation.Scenario) (*relaxationSeries, error) {
	cells := t.Relaxation.DetailSteps * t.Request.OpinionBins
	s := &relaxationSeries{
		CellCount: make([]int, cells), CellSumJ: make([]int, cells), CellSumJ2: make([]int, cells),
		CellPositiveJ: make([]int, cells), CellPositiveV: make([]int, cells),
		CellEligible: make([]int, cells), CellListExpected: make([]float64, cells),
	}
	switch m := scenario.Model.(type) {
	case *simulation.Float64ModelWrapper[dynamics.HKParams]:
		m.M.ObserveFeed = observeLists[dynamics.HKParams](t, s)
	case *simulation.Float64ModelWrapper[dynamics.DeffuantParams]:
		m.M.ObserveFeed = observeLists[dynamics.DeffuantParams](t, s)
	default:
		return nil, fmt.Errorf("unsupported list observer for %T", scenario.Model)
	}
	return s, nil
}

func opinionBin(x float64, bins int) int {
	return max(0, min(bins-1, int((x+1)*float64(bins)/2)))
}

func observeLists[P any](t Task, s *relaxationSeries) func(*model.SMPAgent[float64, P], model.FeedObservation[float64]) {
	r := t.Request
	epsilon := r.Dynamics.Tolerance
	scale := r.Dynamics.RewiringRate / float64(2*r.Population*r.OutDegree)
	return func(a *model.SMPAgent[float64, P], feed model.FeedObservation[float64]) {
		i := len(s.Eligible) - 1
		j, v := len(feed.NeighborDiscordant), len(feed.RecommendedConcordant)
		s.JHistogram[i*(r.OutDegree+1)+j]++
		if j > 0 {
			s.PositiveJ[i]++
		}
		if v > 0 {
			s.PositiveV[i]++
		}
		expected := 0.0
		if j > 0 && v > 0 {
			s.Eligible[i]++
			// All discordant deletions have saturated energy. SMP chooses
			// uniformly from the actual concordant recommendation list.
			for _, post := range feed.RecommendedConcordant {
				d := a.CurOpinion - post.Opinion
				expected += epsilon*epsilon - d*d
			}
			expected *= scale / float64(v)
			s.ListExpected[i] += expected
		}
		if i < t.Relaxation.DetailSteps {
			b := i*r.OpinionBins + opinionBin(a.CurOpinion, r.OpinionBins)
			s.CellCount[b]++
			s.CellSumJ[b] += j
			s.CellSumJ2[b] += j * j
			if j > 0 {
				s.CellPositiveJ[b]++
			}
			if v > 0 {
				s.CellPositiveV[b]++
			}
			if j > 0 && v > 0 {
				s.CellEligible[b]++
				s.CellListExpected[b] += expected
			}
		}
	}
}

// Fixed out-degree allows a lossless N x k list of sorted target IDs.
func snapshotTargets(g *simple.DirectedGraph, population, degree int) []int {
	targets := make([]int, 0, population*degree)
	for u := range population {
		start := len(targets)
		it := g.From(int64(u))
		for it.Next() {
			targets = append(targets, int(it.Node().ID()))
		}
		sort.Ints(targets[start:])
	}
	return targets
}
