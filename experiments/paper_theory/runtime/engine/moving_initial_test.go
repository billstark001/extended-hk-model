package main

import (
	"math"
	"testing"

	"gonum.org/v1/gonum/graph/simple"
	"smp-meso/kinetic"
	"smp-meso/protocol"
)

func TestMovingInitialProjectionRetainsActualOpinionsAndJointGraph(t *testing.T) {
	ops := []float64{-.31, -.29, .29, .31}
	g := simple.NewDirectedGraph()
	for i := range ops {
		g.AddNode(simple.Node(i))
	}
	for u := range ops {
		g.SetEdge(g.NewEdge(g.Node(int64(u)), g.Node(int64((u+1)%len(ops)))))
	}
	task := Task{Projection: "actual", Request: kinetic.RunRequest{OpinionBins: 3, OutDegree: 1}}
	task.Request.Dynamics.OpinionMethod = "measure_moving"
	p, adjustment, err := initialProjection(task, ops, g)
	if err != nil || adjustment != 0 || p.Positions == nil {
		t.Fatalf("moving empirical initial projection: adjustment=%g error=%v", adjustment, err)
	}
	positions, shape, err := p.Positions.DecodeFloat64()
	if err != nil || len(shape) != 1 || shape[0] != len(ops) {
		t.Fatalf("positions shape=%v error=%v", shape, err)
	}
	rho, _, err := p.Rho.DecodeFloat64()
	if err != nil {
		t.Fatal(err)
	}
	edge, edgeShape, err := p.Edge.DecodeFloat64()
	if err != nil || len(edgeShape) != 2 || edgeShape[0] != 4 || edgeShape[1] != 4 {
		t.Fatalf("joint edge shape=%v error=%v", edgeShape, err)
	}
	for i := range ops {
		if math.Float64bits(positions[i]) != math.Float64bits(ops[i]) || rho[i] != .25 {
			t.Fatalf("empirical atom %d was changed", i)
		}
		for j := range ops {
			want := 0.0
			if j == (i+1)%len(ops) {
				want = .25
			}
			if edge[i*len(ops)+j] != want {
				t.Fatalf("edge[%d,%d]=%g want %g", i, j, edge[i*len(ops)+j], want)
			}
		}
	}
	// Historical fixed-grid input retains its B-cell schema and original law.
	task.Request.Dynamics.OpinionMethod = "measure"
	legacy, _, err := initialProjection(task, ops, g)
	if err != nil || legacy.Positions != nil {
		t.Fatalf("legacy projection changed: %v", err)
	}
	oldRho, oldEdge := project(ops, g, task.Request.OpinionBins)
	rho, edge, err = legacy.Decode(task.Request.OpinionBins)
	if err != nil {
		t.Fatal(err)
	}
	for i := range rho {
		if math.Float64bits(rho[i]) != math.Float64bits(oldRho[i]) {
			t.Fatal("legacy node law changed")
		}
	}
	for i := range edge {
		if math.Float64bits(edge[i]) != math.Float64bits(oldEdge[i]) {
			t.Fatal("legacy edge law changed")
		}
	}
}

func TestMovingPairStartsFromTheSameCompleteMicroscopicState(t *testing.T) {
	empty, err := protocol.EncodeFloat64([]float64{}, 0)
	if err != nil {
		t.Fatal(err)
	}
	steps, err := protocol.EncodeFloat64([]float64{0, 1, 2}, 3)
	if err != nil {
		t.Fatal(err)
	}
	request := kinetic.RunRequest{
		RequestID: "empirical", Population: 8, OpinionBins: 5, OutDegree: 2, RecommendationCount: 2,
		Steps: 2, RecordEvery: 1, Dt: 1, ConfidenceMode: "actual_support",
		Dynamics:    kinetic.DynamicsConfig{Type: "hk", OpinionMethod: "measure_moving", Tolerance: .4, Influence: .02, RewiringRate: .04},
		Recommender: kinetic.RecommenderConfig{Type: "opinion_random", Steepness: 4, OpinionTolerance: .4},
		Initial:     kinetic.InitialConfig{Type: "uniform", OpinionMin: -1, OpinionMax: 1, Probabilities: empty},
		Resolution:  kinetic.ResolutionConfig{OpinionQuadraturePoints: 3, OpinionQuadratureRule: "gauss_hermite", ConfidenceQuadraturePoints: 8, ScoreMax: 64, DistanceGridSize: 512},
		Observables: kinetic.ObservablesConfig{NodeEnergy: true, EdgeEnergy: true, MinimumBandwidth: .02, ObjectiveEffectiveSamples: 500, PolarizationThreshold: .8, HomophilyThreshold: .8},
		Snapshots:   kinetic.SnapshotsConfig{RecordSteps: steps, Rho: true, Edge: true},
		Stopping:    kinetic.StoppingConfig{Mode: "fixed_steps", CheckEvery: 1, PatienceSteps: 1},
	}
	for _, rule := range []string{"hk", "deffuant"} {
		t.Run(rule, func(t *testing.T) {
			request.Dynamics.Type = rule
			task := Task{
				ID: rule, Kind: "micro", Request: request, PhysicalDt: 1, SnapshotSteps: []int{0, 1, 2},
				InitialRNG: "split", Projection: "actual", RecordPolicy: "population", EnergyNormalization: "actual",
				Network: "fixed", InitSeed: 7, ProcessSeed: 11, Selection: "weighted", CompactRecords: true,
				MicroOptions:       &microOptions{PostRetainCount: 1},
				MicroscopicInitial: &microscopicInitial{Type: "uniform", Minimum: -1, Maximum: 1, ClipMinimum: -1, ClipMaximum: 1},
			}
			result, err := runMicro(task)
			if err != nil {
				t.Fatal(err)
			}
			if len(result.Pair.Frames) != 3 || len(result.Frames) != 3 {
				t.Fatalf("pair/micro recording incomplete: %d/%d", len(result.Pair.Frames), len(result.Frames))
			}
			for i, frame := range result.Frames {
				if i < len(result.Frames)-1 && frame.MicroscopicOpinions != nil {
					t.Fatalf("continuous terminal opinions were recorded at intermediate step %d", frame.Step)
				}
			}
			terminal := result.Frames[len(result.Frames)-1]
			if len(terminal.MicroscopicOpinions) != request.Population {
				t.Fatal("terminal microscopic opinions are incomplete")
			}
			masses := make([]float64, request.OpinionBins)
			for _, x := range terminal.MicroscopicOpinions {
				bin := max(0, min(request.OpinionBins-1, int((x+1)*float64(request.OpinionBins)/2)))
				masses[bin] += 1 / float64(request.Population)
			}
			for i := range masses {
				if math.Abs(masses[i]-terminal.Rho[i]) > 1e-14 {
					t.Fatal("terminal opinions disagree with the recorded microscopic distribution")
				}
			}
			initial := result.Pair.Frames[0]
			if initial.NodeEnergy == nil || initial.EdgeEnergy == nil || math.Abs(*initial.NodeEnergy-result.Frames[0].ExactNodeEnergy) > 1e-14 || math.Abs(*initial.EdgeEnergy-result.Frames[0].ExactEdgeEnergy) > 1e-14 {
				t.Fatalf("pair did not start at the exact empirical energies: %+v / %+v", initial, result.Frames[0])
			}
			for _, f := range result.Pair.Frames {
				if len(f.Positions) != len(f.Rho) || len(f.Edge) != len(f.Rho)*len(f.Rho) || len(f.ProjectedRho) != request.OpinionBins || len(f.ProjectedEdge) != request.OpinionBins*request.OpinionBins {
					t.Fatalf("native/comparison state dimensions disagree at %d", f.Step)
				}
				for i, mass := range f.Rho {
					row := 0.0
					for j := range f.Rho {
						row += f.Edge[i*len(f.Rho)+j]
					}
					if math.Abs(row-float64(request.OutDegree)*mass) > 1e-12 {
						t.Fatalf("native node/edge compatibility failed at %d", f.Step)
					}
				}
			}
			// More accounts than retained supports must be compressed together,
			// preserving node moments and exporting the initial error ledger.
			task.Request.Population = 24
			compressed, err := runMicro(task)
			if err != nil {
				t.Fatal(err)
			}
			if compressed.Pair.Diagnostics.Moving == nil || compressed.Pair.Diagnostics.Moving.InitialCompressionLedger == nil {
				t.Fatal("initial common compression has no scientific ledger")
			}
			ops, _, err := initialize(task)
			if err != nil {
				t.Fatal(err)
			}
			mean, second := 0.0, 0.0
			for _, x := range ops {
				mean += x / float64(len(ops))
				second += x * x / float64(len(ops))
			}
			f := compressed.Pair.Frames[0]
			gotMean, gotSecond := 0.0, 0.0
			for i, x := range f.Positions {
				gotMean += f.Rho[i] * x
				gotSecond += f.Rho[i] * x * x
			}
			if math.Abs(gotMean-mean) > 1e-14 || math.Abs(gotSecond-second) > 1e-14 {
				t.Fatal("initial common compression failed to preserve empirical M1/M2")
			}
		})
	}
}

func TestMovingMicroOnlyProjectionLedgerMatchesFullLaw(t *testing.T) {
	ops := make([]float64, 7)
	g := simple.NewDirectedGraph()
	for i := range ops {
		g.AddNode(simple.Node(i))
	}
	// Include empty rows, nonnominal degrees and a nonbinary 1/N mass.
	for u := 1; u < len(ops); u++ {
		for j := 1; j <= u; j++ {
			g.SetEdge(g.NewEdge(g.Node(int64(u)), g.Node(int64((u+j)%len(ops)))))
		}
	}
	task := Task{Projection: "fixed_degree_rows", Request: kinetic.RunRequest{OpinionBins: 3, OutDegree: 3}}
	task.Request.Dynamics.OpinionMethod = "measure_moving"
	_, want, err := initialProjection(task, ops, g)
	if err != nil {
		t.Fatal(err)
	}
	got := movingProjectionAdjustment(task, ops, g)
	if math.Float64bits(got) != math.Float64bits(want) {
		t.Fatalf("micro-only projection ledger changed: %g != %g", got, want)
	}
}
