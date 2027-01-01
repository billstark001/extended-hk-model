package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"gonum.org/v1/gonum/graph/simple"
	"math"
	"os"
	"path/filepath"
	"smp-meso/kinetic"
	"smp-meso/protocol"
	"smp/dynamics"
	"smp/model"
	"smp/observables"
	smprng "smp/rng"
	"smp/simulation"
	"sort"
)

// Model construction, stepping and full-state restoration belong to smp.
func microMetadata(t Task, seed uint64) (*simulation.ScenarioMetadata, error) {
	r := t.Request.Dynamics
	rec := t.Request.Recommender
	factories := map[string]string{
		"random": "Random", "opinion_random": "OpinionRandom", "structure_random_l0": "StructureRandom",
	}
	if t.Selection == "ranked" {
		factories["opinion_random"] = "Opinion"
		factories["structure_random_l0"] = "Structure"
	}
	factory, ok := factories[rec.Type]
	if !ok {
		return nil, fmt.Errorf("unsupported micro recommender %q", rec.Type)
	}
	metadata := &simulation.ScenarioMetadata{
		UniqueName: "paper_theory_micro", NetworkType: "Explicit",
		NodeCount: t.Request.Population, NodeFollowCount: t.Request.OutDegree,
		MaxSimulationStep: t.Request.Steps, RecsysFactoryType: factory,
		RNG: smprng.FixedSpec(seed, seed^0xbeef),
		SMPModelPureParams: model.SMPModelPureParams{
			RecsysCount: t.Request.RecommendationCount, PostRetainCount: t.MicroOptions.PostRetainCount,
		},
		CollectItemOptions: model.CollectItemOptions{AgentNumber: true},
		RecSysParams: map[string]any{
			"NoiseStd":         t.MicroOptions.RecommendationNoiseStd,
			"OpRandomNoiseStd": t.MicroOptions.RecommendationNoiseStd,
			"Tolerance":        rec.OpinionTolerance, "Steepness": rec.Steepness,
			"RandomRatio": rec.RandomRatio, "UseCache": true, "LogRecommendations": false,
		},
	}
	switch r.Type {
	case "hk":
		metadata.DynamicsType = simulation.DynamicsTypeHK
		metadata.HKParams = dynamics.HKParams{Tolerance: r.Tolerance, Influence: r.Influence, RewiringRate: r.RewiringRate, RepostRate: t.MicroOptions.RepostRate}
	case "deffuant":
		metadata.DynamicsType = simulation.DynamicsTypeDeffuant
		metadata.DeffuantParams = dynamics.DeffuantParams{Tolerance: r.Tolerance, Influence: r.Influence, RewiringRate: r.RewiringRate, RepostRate: t.MicroOptions.RepostRate}
	default:
		return nil, fmt.Errorf("unsupported micro dynamics %q", r.Type)
	}
	return metadata, nil
}

func makeMicro(t Task, ops []float64, graph *simple.DirectedGraph, seed uint64) (*simulation.Scenario, error) {
	metadata, err := microMetadata(t, seed)
	if err != nil {
		return nil, err
	}
	scenario := simulation.NewScenarioWithOptions("", metadata, simulation.ScenarioOptions{Quiet: true})
	if err := scenario.InitFromState(&simulation.InitialState{Graph: graph, Opinions: ops}); err != nil {
		return nil, err
	}
	return scenario, nil
}

func saveFullCheckpoint(scenario *simulation.Scenario, path string) error {
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	nativeSnapshotVectors = true
	defer func() { nativeSnapshotVectors = false }()
	return scenario.SaveCheckpointTo(path)
}

// project bins node mass and directed-edge mass, both weighted by 1/N.
// Edge entries sum to the actual mean degree; no cell width is applied.
func project(ops []float64, g *simple.DirectedGraph, b int) ([]float64, []float64) {
	rho := make([]float64, b)
	bins := make([]int, len(ops))
	inv := 1 / float64(len(ops))
	for i, x := range ops {
		bins[i] = opinionBin(x, b)
		rho[bins[i]] += inv
	}
	if g == nil {
		return rho, nil
	}
	edge := make([]float64, b*b)
	for u := range ops {
		it := g.From(int64(u))
		for it.Next() {
			v := int(it.Node().ID())
			edge[bins[u]*b+bins[v]] += inv
		}
	}
	return rho, edge
}

// initialProjection preserves the complete empirical opinion/graph law for the
// moving method. Any later support reduction is one joint node/edge map owned
// by the mesoscopic runtime, with its own initial-compression ledger.
func initialProjection(t Task, ops []float64, g *simple.DirectedGraph) (protocol.NodeEdgeProjection, float64, error) {
	b := t.Request.OpinionBins
	var rho, edge []float64
	if t.Request.Dynamics.OpinionMethod == "measure_moving" {
		b = len(ops)
		rho, edge = make([]float64, b), make([]float64, b*b)
		inv := 1 / float64(b)
		for u := range ops {
			rho[u] = inv
			it := g.From(int64(u))
			for it.Next() {
				edge[u*b+int(it.Node().ID())] += inv
			}
		}
	} else {
		rho, edge = project(ops, g, b)
	}
	adjustment := 0.0
	if t.Projection == "fixed_degree_rows" {
		edge, adjustment = feasible(rho, edge, t.Request.OutDegree)
	}
	projection, err := protocol.EncodeNodeEdgeProjection(rho, edge, b)
	if err != nil {
		return projection, adjustment, err
	}
	if t.Request.Dynamics.OpinionMethod == "measure_moving" {
		positions, err := protocol.EncodeFloat64(ops, len(ops))
		if err != nil {
			return projection, adjustment, err
		}
		projection.Positions = &positions
	}
	return projection, adjustment, nil
}

// A micro-only branch reuses its separately stored pair and needs no N by N
// initial matrix. This reproduces the row-adjustment ledger with the same
// nonzero arithmetic as feasible(), including its empty-row fallback.
func movingProjectionAdjustment(t Task, ops []float64, g *simple.DirectedGraph) float64 {
	if t.Projection != "fixed_degree_rows" {
		return 0
	}
	inv, adjustment := 1/float64(len(ops)), 0.0
	for u := range ops {
		count := g.From(int64(u)).Len()
		sum := 0.0
		for j := 0; j < count; j++ {
			sum += inv
		}
		if sum > 0 {
			x := float64(t.Request.OutDegree) * inv * inv / sum
			for j := 0; j < count; j++ {
				adjustment += math.Abs(x - inv)
			}
		} else {
			x := float64(t.Request.OutDegree) * inv * inv
			for range ops {
				adjustment += x
			}
		}
	}
	return adjustment
}

// feasible enforces the pair closure's row sums k*rho without changing rho.
// Empty source rows use random mixing. The returned L1 change is audit evidence.
func feasible(rho, edge []float64, k int) ([]float64, float64) {
	b := len(rho)
	out := append([]float64(nil), edge...)
	change := 0.0
	for i := 0; i < b; i++ {
		sum := 0.0
		for j := 0; j < b; j++ {
			sum += edge[i*b+j]
		}
		for j := 0; j < b; j++ {
			x := float64(k) * rho[i] * rho[j]
			if sum > 0 {
				x = float64(k) * rho[i] * edge[i*b+j] / sum
			}
			change += math.Abs(x - edge[i*b+j])
			out[i*b+j] = x
		}
	}
	return out, change
}

// MicroFrame joins binned pair observables with continuous microscopic energy.
// Time is physical update time; exact edge normalization follows the task policy.
type MicroFrame struct {
	kinetic.InspectionFrame
	ExactNodeEnergy     float64   `json:"exact_node_energy"`
	ExactEdgeEnergy     float64   `json:"exact_edge_energy"`
	Rewires             int       `json:"rewires"`
	MeanDegree          float64   `json:"mean_degree"`
	ExactVariance       *float64  `json:"exact_variance,omitempty"`
	ExactDiscordant     *float64  `json:"exact_discordant,omitempty"`
	Projected           bool      `json:"projected"`
	MicroscopicOpinions []float64 `json:"microscopic_opinions,omitempty"`
	MicroscopicTargets  []int     `json:"microscopic_targets,omitempty"`
	HasBudgets          bool      `json:"-"`
}

// MicroResult pairs one physical microscopic start with its projected trace.
// InitialHash identifies opinions and graph edges; ProjectionL1 reports closure
// adjustment. Audits are conditional process branches, not independent starts.
type MicroResult struct {
	InitialHash  string              `json:"initial_hash"`
	ProjectionL1 float64             `json:"projection_l1"`
	Frames       []MicroFrame        `json:"frames"`
	Pair         kinetic.TraceResult `json:"pair"`
	Audits       []MicroAudit        `json:"audits"`
	Outcome      *MicroOutcome       `json:"outcome,omitempty"`
	Stopping     *microStopResult    `json:"stopping,omitempty"`
	Checkpoint   *microCheckpointRef `json:"checkpoint,omitempty"`
	Relaxation   *relaxationSeries   `json:"relaxation,omitempty"`
}

type microStopResult struct {
	Mode          string `json:"mode"`
	ExecutedSteps int    `json:"executed_steps"`
	MaxSteps      int    `json:"max_steps"`
	StopReason    string `json:"stop_reason"`
	StableSteps   int    `json:"stable_steps"`
}

type microCheckpointRef struct {
	Path          string `json:"path"`
	SHA256        string `json:"sha256"`
	CompletedStep int    `json:"completed_step"`
	StableSteps   int    `json:"stable_steps"`
	InitialHash   string `json:"initial_hash"`
	ProcessSeed   uint64 `json:"process_seed"`
}

func opinionVariance(opinions []float64) float64 {
	var mean, variance float64
	for _, x := range opinions {
		mean += x / float64(len(opinions))
	}
	for _, x := range opinions {
		variance += (x - mean) * (x - mean) / float64(len(opinions))
	}
	return variance
}

func runMicro(t Task) (MicroResult, error) {
	var out MicroResult
	naturalStop := t.MicroStopping != nil
	if err := validateRelaxation(t); err != nil {
		return out, err
	}
	if t.InitialRNG != "shared" && t.InitialRNG != "split" {
		return out, fmt.Errorf("initial_rng must be shared or split")
	}
	if t.Projection != "fixed_degree_rows" && t.Projection != "actual" {
		return out, fmt.Errorf("unknown projection policy")
	}
	if t.RecordPolicy != "audit" && t.RecordPolicy != "population" && t.RecordPolicy != "outcome" {
		return out, fmt.Errorf("unknown recording policy")
	}
	if t.EnergyNormalization != "nominal" && t.EnergyNormalization != "actual" {
		return out, fmt.Errorf("unknown energy normalization")
	}
	if t.MicroOptions == nil || t.MicroOptions.PostRetainCount != 1 || t.MicroOptions.RepostRate != 0 || t.MicroOptions.RecommendationNoiseStd != 0 {
		return out, fmt.Errorf("this micro audit requires explicit no-history, no-repost, no-noise options")
	}
	if t.Selection != "weighted" && t.Selection != "ranked" {
		return out, fmt.Errorf("invalid recommendation selection")
	}
	if err := t.Request.Validate(); err != nil {
		return out, err
	}
	if (t.RecordPolicy == "outcome") != (t.OutcomeProtocol != nil) || (t.OutcomeProtocol != nil && (t.Kind != "micro_only" || naturalStop || t.Relaxation != nil)) {
		return out, fmt.Errorf("outcome recording requires a fixed-horizon microscopic outcome protocol")
	}
	var outcomeErr error
	out.Outcome, outcomeErr = newMicroOutcome(t.OutcomeProtocol, t.Request.Dynamics.Tolerance, t.Request.Dynamics.Influence, t.Request.Steps)
	if outcomeErr != nil {
		return out, outcomeErr
	}
	method := t.Request.Dynamics.OpinionMethod
	if t.Request.Dt != 1 || t.PhysicalDt != 1 || (method != "measure" && method != "measure_moving") {
		return out, fmt.Errorf("micro comparison requires measure or measure_moving and unit physical dt")
	}
	if method == "measure_moving" && len(t.AuditSteps) > 0 && t.Branches > 0 {
		return out, fmt.Errorf("moving conditional process audits require an actual-support audit implementation")
	}
	ops, g, err := initialize(t)
	if err != nil {
		return out, err
	}
	// Lifted continuations consume only the initialized SMP checkpoint.
	// No projected state, energy observation or physical update is needed.
	if t.Kind == "initial_checkpoint" {
		if t.CheckpointDir == "" {
			return out, fmt.Errorf("initial_checkpoint requires checkpoint_dir")
		}
		scenario, err := makeMicro(t, ops, g, t.ProcessSeed)
		if err != nil {
			return out, err
		}
		return out, saveFullCheckpoint(scenario, filepath.Join(t.CheckpointDir, "checkpoint-000000000.msgpack.lz4"))
	}
	pairs := [][2]int{}
	for u := range ops {
		it := g.From(int64(u))
		for it.Next() {
			pairs = append(pairs, [2]int{u, int(it.Node().ID())})
		}
	}
	sort.Slice(pairs, func(i, j int) bool {
		if pairs[i][0] != pairs[j][0] {
			return pairs[i][0] < pairs[j][0]
		}
		return pairs[i][1] < pairs[j][1]
	})
	bytes, _ := json.Marshal(struct {
		Opinions []float64
		Edges    [][2]int
	}{ops, pairs})
	out.InitialHash = fmt.Sprintf("%x", sha256.Sum256(bytes))
	if t.Kind == "micro_only" {
		if method == "measure_moving" {
			out.ProjectionL1 = movingProjectionAdjustment(t, ops, g)
		} else if t.Projection == "fixed_degree_rows" {
			rho, edge := project(ops, g, t.Request.OpinionBins)
			_, out.ProjectionL1 = feasible(rho, edge, t.Request.OutDegree)
		}
	} else {
		projection, adj, e := initialProjection(t, ops, g)
		if e != nil {
			return out, e
		}
		out.ProjectionL1 = adj
		options := t.traceOptions(&projection)
		if t.Relaxation != nil {
			options.RewiringEligibility = t.Relaxation.Eligibility
		}
		out.Pair, err = kinetic.TraceFromState(t.Request, options)
		if err != nil {
			return out, err
		}
	}
	wanted := map[int]bool{}
	for _, k := range t.SnapshotSteps {
		wanted[k] = true
	}
	if t.Kind == "pair_only" {
		return out, nil
	}
	m, err := makeMicro(t, ops, g, t.ProcessSeed)
	if err != nil {
		return out, err
	}
	if t.Relaxation != nil {
		out.Relaxation, err = observeRelaxation(t, m)
		if err != nil {
			return out, err
		}
	}
	audits := map[int]bool{}
	for _, k := range t.AuditSteps {
		audits[k] = true
	}
	axis := out.Pair.Axis
	if t.Kind == "micro_only" && t.RecordPolicy == "audit" {
		axis = make([]float64, t.Request.OpinionBins)
		dx := (t.Request.Initial.OpinionMax - t.Request.Initial.OpinionMin) / float64(len(axis))
		for i := range axis {
			axis[i] = t.Request.Initial.OpinionMin + (float64(i)+0.5)*dx
		}
	}
	rewires := 0
	cumulativeRw := 0.0
	for step := 0; step <= t.Request.Steps; step++ {
		// Step updates SMP's original stability counter. Use its public halt
		// predicate, including the strict >60 count, rather than reimplement it.
		halted := naturalStop && step >= t.MicroStopping.MinimumSteps && m.NaturalStopReached()
		terminal := step == t.Request.Steps || halted
		if out.Outcome != nil {
			opinions := m.Model.GetOpinions()
			if err := out.Outcome.observe(step, t.Request.Dynamics.Influence, t.Request.Dynamics.Tolerance, opinions); err != nil {
				return out, err
			}
			if terminal {
				out.Outcome.TerminalVariance = opinionVariance(opinions)
			}
		}
		if t.CheckpointDir != "" && !naturalStop && wanted[step] {
			path := filepath.Join(t.CheckpointDir, fmt.Sprintf("checkpoint-%09d.msgpack.lz4", step))
			if err := saveFullCheckpoint(m, path); err != nil {
				return out, fmt.Errorf("save full-state checkpoint: %w", err)
			}
		}
		if audits[step] && t.Branches > 0 {
			a, err := audit(t, m)
			if err != nil {
				return out, err
			}
			out.Audits = append(out.Audits, a)
		}
		var opinions []float64
		if out.Outcome == nil && (wanted[step] || step == 0 || step%t.Request.RecordEvery == 0 || terminal) {
			opinions = m.Model.GetOpinions()
			fields := t.Request.Snapshots
			projected := (t.RecordPolicy == "audit" || fields.Rho || fields.Edge) && (!t.CompactRecords || wanted[step] || step == 0 || terminal)
			var edge []float64
			f := kinetic.InspectionFrame{Time: float64(step), Step: step}
			if projected {
				var rho []float64
				var graph *simple.DirectedGraph
				if t.RecordPolicy == "audit" || (fields.Edge && (wanted[step] || terminal)) {
					graph = m.Model.GetGraph()
				}
				rho, edge = project(opinions, graph, t.Request.OpinionBins)
				if t.RecordPolicy == "audit" {
					f = kinetic.DescribeState(axis, rho, edge, t.Request.Dynamics.Tolerance, t.Request.OutDegree, t.traceOptions(nil))
					f.Time, f.Step = float64(step), step
				}
				if fields.Rho {
					f.Rho = rho
				}
				if fields.Edge && (wanted[step] || terminal) {
					f.Edge = edge
				}
			}
			energy, err := observables.MeasureEnergy(opinions, m.Model.GetGraph(), t.Request.Dynamics.Tolerance, 1)
			if err != nil {
				return out, err
			}
			// The manuscript normalizes by N*k, including ER graphs. The
			// shared observable normalizes by the actual number of edges.
			u := energy.Population
			e := energy.Edge * float64(energy.Edges) / float64(energy.Nodes*t.Request.OutDegree)
			if t.EnergyNormalization == "actual" {
				if t.Network == "fixed" && energy.Edges != energy.Nodes*t.Request.OutDegree {
					return out, fmt.Errorf("fixed degree was not conserved")
				}
				e = energy.Edge
			}
			var variance, discordant *float64
			if t.RecordPolicy == "population" {
				if t.Inspection.Variance {
					variance = new(opinionVariance(opinions))
				}
				if t.Inspection.Discordant {
					discordant = new(float64)
					for u, x := range opinions {
						it := m.Model.GetGraph().From(int64(u))
						for it.Next() {
							if math.Abs(x-opinions[int(it.Node().ID())]) > t.Request.Dynamics.Tolerance {
								*discordant += 1 / float64(energy.Nodes*t.Request.OutDegree)
							}
						}
					}
				}
			}
			sum := float64(energy.Edges) / float64(energy.Nodes)
			if projected && t.RecordPolicy == "audit" {
				sum = 0
				for _, x := range edge {
					sum += x
				}
			}
			frame := MicroFrame{InspectionFrame: f, ExactNodeEnergy: u, ExactEdgeEnergy: e, Rewires: rewires, MeanDegree: sum, ExactVariance: variance, ExactDiscordant: discordant, Projected: projected}
			if terminal || (out.Relaxation != nil && projected) {
				frame.MicroscopicOpinions = opinions
			}
			if out.Relaxation != nil {
				frame.HasBudgets = true
				frame.BudgetRewire = cumulativeRw
				if step > 0 {
					frame.BudgetMotion = e - out.Frames[0].ExactEdgeEnergy - cumulativeRw
				}
				if projected {
					frame.MicroscopicTargets = snapshotTargets(m.Model.GetGraph(), len(opinions), t.Request.OutDegree)
				}
			}
			out.Frames = append(out.Frames, frame)
		}
		if terminal {
			if naturalStop {
				reason := "horizon"
				if halted {
					reason = "halt"
				}
				out.Stopping = &microStopResult{Mode: "ehk_natural", ExecutedSteps: step,
					MaxSteps: t.Request.Steps, StopReason: reason, StableSteps: m.StableSteps}
				if t.CheckpointDir != "" {
					path, err := filepath.Abs(filepath.Join(t.CheckpointDir, fmt.Sprintf("checkpoint-%09d.msgpack.lz4", step)))
					if err != nil {
						return out, err
					}
					if err := saveFullCheckpoint(m, path); err != nil {
						return out, fmt.Errorf("save terminal checkpoint: %w", err)
					}
					body, err := os.ReadFile(path)
					if err != nil {
						return out, err
					}
					out.Checkpoint = &microCheckpointRef{Path: path, SHA256: fmt.Sprintf("%x", sha256.Sum256(body)),
						CompletedStep: step, StableSteps: m.StableSteps, InitialHash: out.InitialHash, ProcessSeed: t.ProcessSeed}
				}
			}
			break
		}
		if step < t.Request.Steps {
			if out.Relaxation != nil {
				out.Relaxation.beginStep(t.Request.OutDegree)
			}
			rw, displacement := m.Step()
			rewires += rw
			if out.Relaxation != nil {
				out.Relaxation.MaxDisplacement = append(out.Relaxation.MaxDisplacement, displacement)
				out.Relaxation.StableSteps = append(out.Relaxation.StableSteps, m.StableSteps)
				if rw > 0 {
					// The committed graph evaluated at the pre-step opinions isolates
					// real replacements independently of the subsequent motion.
					frozen, err := observables.MeasureEnergy(opinions, m.Model.GetGraph(), t.Request.Dynamics.Tolerance, 1)
					if err != nil {
						return out, err
					}
					cumulativeRw += frozen.Edge - out.Frames[step].ExactEdgeEnergy
				}
			}
		}
	}
	return out, nil
}
