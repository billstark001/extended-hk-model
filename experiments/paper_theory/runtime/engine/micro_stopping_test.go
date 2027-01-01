package main

import (
	"crypto/sha256"
	"fmt"
	"os"
	"testing"

	"smp-meso/kinetic"
	"smp-meso/protocol"
	"smp/simulation"
)

func stoppingTestTask(t *testing.T, steps int) Task {
	t.Helper()
	empty, err := protocol.EncodeFloat64([]float64{}, 0)
	if err != nil {
		t.Fatal(err)
	}
	observations, err := protocol.EncodeFloat64([]float64{0, 1}, 2)
	if err != nil {
		t.Fatal(err)
	}
	return Task{
		ID: "natural", Kind: "micro_only", PhysicalDt: 1, SnapshotSteps: []int{0, 1, steps},
		InitialRNG: "split", Projection: "actual", RecordPolicy: "population", EnergyNormalization: "actual",
		Network: "fixed", InitSeed: 7, ProcessSeed: 11, Selection: "weighted", CompactRecords: true,
		MicroOptions: &microOptions{PostRetainCount: 1},
		// A constant physical state makes the first possible halt exactly known.
		MicroscopicInitial: &microscopicInitial{Type: "uniform", Minimum: -1, Maximum: 1, ClipMinimum: 0, ClipMaximum: 0},
		MicroStopping:      &microStoppingOptions{Mode: "ehk_natural"},
		Request: kinetic.RunRequest{
			RequestID: "natural", Population: 8, OpinionBins: 5, OutDegree: 2, RecommendationCount: 2,
			Steps: steps, RecordEvery: 10, Dt: 1, ConfidenceMode: "cell_average",
			Dynamics:    kinetic.DynamicsConfig{Type: "hk", OpinionMethod: "measure", Tolerance: .4, Influence: .02, RewiringRate: .04},
			Recommender: kinetic.RecommenderConfig{Type: "random", Steepness: 1, OpinionTolerance: .4},
			Initial:     kinetic.InitialConfig{Type: "uniform", OpinionMin: -1, OpinionMax: 1, Probabilities: empty},
			Resolution:  kinetic.ResolutionConfig{OpinionQuadraturePoints: 3, OpinionQuadratureRule: "gauss_hermite", ConfidenceQuadraturePoints: 8, ScoreMax: 64, DistanceGridSize: 512},
			Observables: kinetic.ObservablesConfig{NodeEnergy: true, EdgeEnergy: true, MinimumBandwidth: .02, ObjectiveEffectiveSamples: 500, PolarizationThreshold: .8, HomophilyThreshold: .8},
			Snapshots:   kinetic.SnapshotsConfig{RecordSteps: observations, Rho: true, Edge: true},
			Stopping:    kinetic.StoppingConfig{Mode: "fixed_steps", CheckEvery: 1, PatienceSteps: 1},
		},
	}
}

func TestNaturalMicroStoppingUsesEHKPredicateAndRetainsOffGridTerminal(t *testing.T) {
	for _, rule := range []string{"hk", "deffuant"} {
		for _, recommender := range []string{"random", "opinion_random", "structure_random_l0"} {
			t.Run(rule+"/"+recommender, func(t *testing.T) {
				task := stoppingTestTask(t, 200)
				task.Request.Dynamics.Type = rule
				task.Request.Recommender.Type = recommender
				task.Request.Recommender.Steepness = 4
				ops, graph, err := initialize(task)
				if err != nil {
					t.Fatal(err)
				}
				control, err := makeMicro(task, ops, graph, task.ProcessSeed)
				if err != nil {
					t.Fatal(err)
				}
				completed := 0
				for !control.NaturalStopReached() && completed < task.Request.Steps {
					control.Step()
					completed++
				}
				result, err := runMicro(task)
				if err != nil {
					t.Fatal(err)
				}
				stop := result.Stopping
				if completed != 61 || stop == nil || stop.ExecutedSteps != completed || stop.StableSteps != 61 || stop.StopReason != "halt" {
					t.Fatalf("EHK natural endpoint lost: control=%d result=%+v", completed, stop)
				}
				final := result.Frames[len(result.Frames)-1]
				if final.Step != 61 || final.Time != 61 || len(final.Rho) != 5 || len(final.Edge) != 25 || len(final.MicroscopicOpinions) != 8 {
					t.Fatal("off-grid terminal fields were not recorded")
				}
				if len(result.Pair.Frames) != 0 {
					t.Fatal("pure micro stopping evolved a measure prediction")
				}
			})
		}
	}
}

func TestNaturalMicroCapAndLegacyFixedWindowRemainDistinct(t *testing.T) {
	task := stoppingTestTask(t, 20)
	result, err := runMicro(task)
	if err != nil || result.Stopping == nil || result.Stopping.StopReason != "horizon" || result.Stopping.ExecutedSteps != 20 {
		t.Fatalf("fixed cap was not honored: %+v, %v", result.Stopping, err)
	}
	task = stoppingTestTask(t, 80)
	task.MicroStopping = nil
	result, err = runMicro(task)
	if err != nil || result.Stopping != nil || result.Frames[len(result.Frames)-1].Step != 80 {
		t.Fatal("natural stopping changed a frozen fixed-window task")
	}
	task = stoppingTestTask(t, 20001)
	if _, err := runMicro(task); err == nil {
		t.Fatal("natural micro run exceeded the 20000-step cap")
	}
}

func TestNaturalTerminalCheckpointPreservesNativeStabilityAndState(t *testing.T) {
	task := stoppingTestTask(t, 200)
	task.CheckpointDir = t.TempDir()
	result, err := runMicro(task)
	if err != nil || result.Checkpoint == nil {
		t.Fatalf("terminal checkpoint missing: %v", err)
	}
	ref := result.Checkpoint
	body, err := os.ReadFile(ref.Path)
	if err != nil || ref.SHA256 != fmt.Sprintf("%x", sha256.Sum256(body)) {
		t.Fatal("checkpoint reference is not authenticated")
	}
	snapshot, _, err := simulation.ReadCheckpoint(ref.Path)
	if err != nil {
		t.Fatal(err)
	}
	state, err := simulation.InspectFloat64Checkpoint(snapshot)
	if err != nil || state.CompletedStep != 61 || ref.CompletedStep != 61 || ref.InitialHash != result.InitialHash || ref.ProcessSeed != task.ProcessSeed {
		t.Fatalf("checkpoint identity changed: %+v, %v", ref, err)
	}
	restored := simulation.NewScenarioWithOptions("", snapshot.Metadata, simulation.ScenarioOptions{Quiet: true})
	if err := restored.InitFromCheckpoint(snapshot, false); err != nil || !restored.NaturalStopReached() || restored.StableSteps != 61 {
		t.Fatalf("native continuation lost the natural stopping counter: %v", err)
	}
}

func TestCheckpointOnlySkipsTraceAndPhysicalUpdates(t *testing.T) {
	task := stoppingTestTask(t, 2)
	task.Kind, task.CheckpointDir, task.MicroStopping = "initial_checkpoint", t.TempDir(), nil
	task.SnapshotSteps = nil
	out, err := runMicro(task)
	if err != nil {
		t.Fatal(err)
	}
	if out.InitialHash != "" || len(out.Frames) != 0 || len(out.Pair.Frames) != 0 {
		t.Fatal("checkpoint-only request observed a trajectory")
	}
	paths, err := os.ReadDir(task.CheckpointDir)
	if err != nil || len(paths) != 1 || paths[0].Name() != "checkpoint-000000000.msgpack.lz4" {
		t.Fatalf("expected exactly the step zero checkpoint: %v %v", paths, err)
	}
}

func TestOutcomeUsesOnlyExtremaAndTerminalVariance(t *testing.T) {
	task := stoppingTestTask(t, 8)
	task.MicroStopping = nil
	task.Inspection.Variance = true
	control, err := runMicro(task)
	if err != nil {
		t.Fatal(err)
	}
	task.RecordPolicy = "outcome"
	task.OutcomeProtocol = &MicroOutcomeProtocol{Schema: "finite-account-outcomes-v1", DiameterTolerance: .01, CertifySeparation: true}
	out, err := runMicro(task)
	if err != nil {
		t.Fatal(err)
	}
	if len(out.Frames) > 0 || len(out.Outcome.Extrema) != 9 ||
		out.Outcome.TerminalVariance != *control.Frames[len(control.Frames)-1].ExactVariance {
		t.Fatal("outcome recording produced redundant frames or lost terminal data")
	}
}
