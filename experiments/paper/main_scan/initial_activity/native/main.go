// A one-opportunity adapter around the original SMP generator. No graph,
// opinion vector, exposure list, trajectory or checkpoint is written to disk.
package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"

	"smp/dynamics"
	"smp/model"
	smprng "smp/rng"
	"smp/simulation"
)

const metricCount = 4

type config struct {
	Repeats     int       `json:"repeats"`
	Nodes       int       `json:"nodes"`
	Follow      int       `json:"follow"`
	Recommended int       `json:"recommended"`
	Bins        int       `json:"bins"`
	Alpha       float64   `json:"alpha"`
	Q           float64   `json:"q"`
	Noise       float64   `json:"noise"`
	MixRate     float64   `json:"mix_rate"`
	Epsilons    []float64 `json:"epsilons"`
	Seed1       uint64    `json:"-"`
	Seed2       uint64    `json:"-"`
	Seed1Hex    string    `json:"seed1_base"`
	Seed2Hex    string    `json:"seed2_base"`
}

// The four entries are always h, m, R, V. SumSquare is over agents;
// Cluster* entries are over whole independent initial-state replicates.
type binStats struct {
	Policy             string               `json:"policy"`
	Epsilon            float64              `json:"epsilon"`
	Bin                int                  `json:"bin"`
	Lower              float64              `json:"lower"`
	Upper              float64              `json:"upper"`
	Count              int                  `json:"count"`
	Sum                [metricCount]float64 `json:"sum"`
	SumSquare          [metricCount]float64 `json:"sum_square"`
	Clusters           int                  `json:"clusters"`
	ClusterSumSquare   [metricCount]float64 `json:"cluster_sum_square"`
	ClusterCountSum    [metricCount]float64 `json:"cluster_count_times_sum"`
	ClusterCountSquare float64              `json:"cluster_count_square"`
}

type runRecord struct {
	Policy                   string                 `json:"policy"`
	Epsilon                  float64                `json:"epsilon"`
	Repeat                   int                    `json:"repeat"`
	Seed1                    string                 `json:"seed1"`
	Seed2                    string                 `json:"seed2"`
	InitialHash              string                 `json:"initial_sha256"`
	Edges                    int                    `json:"edges"`
	H                        float64                `json:"h"`
	M                        float64                `json:"m"`
	R                        float64                `json:"R"`
	V                        float64                `json:"V"`
	Completed                int                    `json:"completed"`
	Attempts                 int                    `json:"attempts"`
	InvalidConcordantTargets int                    `json:"invalid_concordant_targets"`
	MaxUpdateResidual        float64                `json:"max_update_residual"`
	BinCounts                []int                  `json:"-"`
	BinSums                  [][metricCount]float64 `json:"-"`
	BinSumSquares            [][metricCount]float64 `json:"-"`
}

type output struct {
	Schema      string      `json:"schema"`
	Config      config      `json:"config"`
	Metrics     []string    `json:"metric_order"`
	RNGProtocol string      `json:"rng_protocol"`
	Pairing     string      `json:"pairing"`
	Persistence string      `json:"persistence"`
	Runs        []runRecord `json:"runs"`
	Bins        []binStats  `json:"bins"`
}

func fatal(err error) { fmt.Fprintln(os.Stderr, err); os.Exit(1) }

func main() {
	c := config{}
	var eps string
	flag.IntVar(&c.Repeats, "repeats", 256, "independent initial states per epsilon and policy")
	flag.IntVar(&c.Nodes, "nodes", 500, "ER node count")
	flag.IntVar(&c.Follow, "follow", 15, "expected ER out-degree")
	flag.IntVar(&c.Recommended, "recommended", 10, "requested recommendation slots")
	flag.IntVar(&c.Bins, "bins", 20, "equal initial-opinion bins on [-1,1]")
	flag.Float64Var(&c.Alpha, "alpha", .05, "HK influence fraction")
	flag.Float64Var(&c.Q, "q", .05, "conditional rewiring probability")
	flag.Float64Var(&c.Noise, "noise", .1, "original recommender NoiseStd")
	flag.Float64Var(&c.MixRate, "mix-rate", .1, "uniform exploration fraction")
	flag.StringVar(&eps, "epsilon", ".45", "comma-separated confidence radii")
	flag.Uint64Var(&c.Seed1, "seed1", 20261205, "base seed1; repeat index is added")
	flag.Uint64Var(&c.Seed2, "seed2", 1844712, "base seed2; repeat index is added")
	flag.Parse()
	if c.Repeats < 1 || c.Bins < 1 {
		fatal(fmt.Errorf("repeats and bins must be positive"))
	}
	for _, e := range strings.Split(eps, ",") {
		v, err := strconv.ParseFloat(strings.TrimSpace(e), 64)
		if err != nil || math.IsNaN(v) || v <= 0 || v > 2 {
			fatal(fmt.Errorf("invalid epsilon %q", e))
		}
		c.Epsilons = append(c.Epsilons, v)
	}
	c.Seed1Hex = fmt.Sprintf("0x%016x", c.Seed1)
	c.Seed2Hex = fmt.Sprintf("0x%016x", c.Seed2)
	o := output{Schema: "ehk-initial-activity-v1", Config: c,
		Metrics: []string{"h", "m", "R", "V"}, RNGProtocol: smprng.AlgorithmPCG64DXSMV1,
		Pairing:     "same seed pair across policies and epsilons; initial graph/opinion SHA256 equality checked",
		Persistence: "EnableDumps=false; transient graph and opinions in RAM only; no trajectory/checkpoint cache"}
	policies := []string{"StructureM9", "OpinionM9"}
	for _, e := range c.Epsilons {
		agg := make([]binStats, len(policies)*c.Bins)
		for p, policy := range policies {
			for b := 0; b < c.Bins; b++ {
				agg[p*c.Bins+b] = binStats{Policy: policy, Epsilon: e, Bin: b,
					Lower: -1 + 2*float64(b)/float64(c.Bins), Upper: -1 + 2*float64(b+1)/float64(c.Bins)}
			}
		}
		for rep := 0; rep < c.Repeats; rep++ {
			var initialHash string
			for p, policy := range policies {
				r, err := measure(c, e, rep, policy)
				if err != nil {
					fatal(err)
				}
				if p == 0 {
					initialHash = r.InitialHash
				} else if r.InitialHash != initialHash {
					fatal(fmt.Errorf("pairing failed at epsilon=%g repeat=%d", e, rep))
				}
				for b := 0; b < c.Bins; b++ {
					a := &agg[p*c.Bins+b]
					n := r.BinCounts[b]
					a.Clusters++
					a.Count += n
					a.ClusterCountSquare += float64(n * n)
					for k := 0; k < metricCount; k++ {
						s := r.BinSums[b][k]
						a.Sum[k] += s
						a.SumSquare[k] += r.BinSumSquares[b][k]
						a.ClusterSumSquare[k] += s * s
						a.ClusterCountSum[k] += float64(n) * s
					}
				}
				o.Runs = append(o.Runs, r)
			}
		}
		o.Bins = append(o.Bins, agg...)
	}
	enc := json.NewEncoder(os.Stdout)
	if err := enc.Encode(o); err != nil {
		fatal(err)
	}
}

func measure(c config, e float64, rep int, policy string) (runRecord, error) {
	rng := smprng.FixedSpec(c.Seed1+uint64(rep), c.Seed2+uint64(rep))
	meta := &simulation.ScenarioMetadata{
		UniqueName: fmt.Sprintf("initial-%s-%d", policy, rep), DynamicsType: simulation.DynamicsTypeHK,
		RNG: rng, NetworkType: "Random", NodeCount: c.Nodes, NodeFollowCount: c.Follow,
		MaxSimulationStep: 1, RecsysFactoryType: policy,
		HKParams:           dynamics.HKParams{Tolerance: e, Influence: c.Alpha, RewiringRate: c.Q, RepostRate: 0},
		SMPModelPureParams: model.SMPModelPureParams{RecsysCount: c.Recommended, PostRetainCount: 0},
		RecSysParams:       map[string]any{"NoiseStd": c.Noise, "MixRate": c.MixRate, "LogRecommendations": false},
	}
	s := simulation.NewScenarioWithOptions(".", meta, simulation.ScenarioOptions{
		EnableDumps: false, Quiet: true, FixedHorizon: true})
	if err := s.InitError(); err != nil {
		return runRecord{}, err
	}
	m := s.Model.(*simulation.Float64ModelWrapper[dynamics.HKParams]).M
	x := s.Model.GetOpinions()
	old := make([]map[int64]bool, c.Nodes)
	hasher := sha256.New()
	var buf [8]byte
	for i := 0; i < c.Nodes; i++ {
		binary.LittleEndian.PutUint64(buf[:], math.Float64bits(x[i]))
		hasher.Write(buf[:])
		old[i] = map[int64]bool{}
		iter := m.Graph.From(int64(i))
		ids := []int64{}
		for iter.Next() {
			ids = append(ids, iter.Node().ID())
		}
		sort.Slice(ids, func(a, b int) bool { return ids[a] < ids[b] })
		binary.LittleEndian.PutUint64(buf[:], uint64(i))
		hasher.Write(buf[:])
		binary.LittleEndian.PutUint64(buf[:], uint64(len(ids)))
		hasher.Write(buf[:])
		for _, j := range ids {
			old[i][j] = true
			binary.LittleEndian.PutUint64(buf[:], uint64(j))
			hasher.Write(buf[:])
		}
	}
	r := runRecord{Policy: policy, Epsilon: e, Repeat: rep, Seed1: rng.Seed1, Seed2: rng.Seed2,
		InitialHash: hex.EncodeToString(hasher.Sum(nil)),
		BinCounts:   make([]int, c.Bins), BinSums: make([][metricCount]float64, c.Bins),
		BinSumSquares: make([][metricCount]float64, c.Bins)}
	for _, row := range old {
		r.Edges += len(row)
	}
	values := make([][metricCount]float64, c.Nodes)
	seen := make([]bool, c.Nodes)
	m.ObserveFeed = func(a *model.SMPAgent[float64, dynamics.HKParams], f model.FeedObservation[float64]) {
		i := int(a.ID)
		seen[i] = true
		valid := 0
		for _, p := range f.RecommendedConcordant {
			if a.CanFollow(p.AgentID) {
				valid++
			} else {
				r.InvalidConcordantTargets++
			}
		}
		if len(f.NeighborDiscordant) > 0 && len(f.RecommendedConcordant) > 0 {
			values[i][0] = float64(valid) / float64(len(f.RecommendedConcordant))
		}
		var delta float64
		for _, p := range f.NeighborConcordant {
			delta += p.Opinion - a.CurOpinion
		}
		for _, p := range f.RecommendedConcordant {
			delta += p.Opinion - a.CurOpinion
		}
		count := len(f.NeighborConcordant) + len(f.RecommendedConcordant)
		if count > 0 {
			delta /= float64(count)
		}
		values[i][1] = math.Abs(delta)
		err := math.Abs((a.NextOpinion - a.CurOpinion) - c.Alpha*delta)
		r.MaxUpdateResidual = math.Max(r.MaxUpdateResidual, err)
	}
	completed, _ := s.Step()
	counted := 0
	for _, a := range m.Schedule.Agents {
		i := int(a.ID)
		if !seen[i] {
			return r, fmt.Errorf("missing feed for agent %d", i)
		}
		if a.NextFollow != nil {
			r.Attempts++
			f := a.NextFollow
			if !old[i][f.Follow] && m.Graph.HasEdgeFromTo(a.ID, f.Follow) && !m.Graph.HasEdgeFromTo(a.ID, f.Unfollow) {
				values[i][2] = 1
				counted++
			}
		}
		values[i][3] = math.Abs(a.CurOpinion - x[i])
		if math.Abs(values[i][3]-c.Alpha*values[i][1]) > 1e-13 {
			return r, fmt.Errorf("opinion identity failed for agent %d", i)
		}
		b := int((x[i] + 1) * float64(c.Bins) / 2)
		if b >= c.Bins {
			b = c.Bins - 1
		}
		if b < 0 {
			b = 0
		}
		r.BinCounts[b]++
		for k, v := range values[i] {
			r.BinSums[b][k] += v
			r.BinSumSquares[b][k] += v * v
		}
		r.H += values[i][0] / float64(c.Nodes)
		r.M += values[i][1] / float64(c.Nodes)
		r.R += values[i][2] / float64(c.Nodes)
		r.V += values[i][3] / float64(c.Nodes)
	}
	if counted != completed {
		return r, fmt.Errorf("actual replacement tally %d differs from native %d", counted, completed)
	}
	r.Completed = completed
	if r.MaxUpdateResidual > 1e-13 {
		return r, fmt.Errorf("HK update residual %g", r.MaxUpdateResidual)
	}
	return r, nil
}
