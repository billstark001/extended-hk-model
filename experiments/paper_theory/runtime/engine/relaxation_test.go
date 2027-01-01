package main

import (
	"bytes"
	"math"
	"slices"
	"testing"

	"github.com/vmihailenco/msgpack/v5"
	"smp-meso/kinetic"
	"smp-meso/protocol"
	"smp/dynamics"
	"smp/model"
)

func relaxationTestTask(t *testing.T, steps, prefix int) Task {
	task := stoppingTestTask(t, steps)
	task.Request.RecordEvery = 1
	task.MicroStopping.MinimumSteps = prefix
	task.Relaxation = &relaxationOptions{Eligibility: "observed", DetailSteps: prefix}
	return task
}

func TestRelaxationObserverUsesActualPreCommitLists(t *testing.T) {
	task := relaxationTestTask(t, 1, 1)
	ops, g, err := initialize(task)
	if err != nil {
		t.Fatal(err)
	}
	scenario, err := makeMicro(task, ops, g, task.ProcessSeed)
	if err != nil {
		t.Fatal(err)
	}
	s, err := observeRelaxation(task, scenario)
	if err != nil {
		t.Fatal(err)
	}
	s.beginStep(task.Request.OutDegree)
	feed := observeLists[dynamics.HKParams](task, s)
	posts := []*model.PostRecord[float64]{{Opinion: .1}, {Opinion: .3}}
	a := &model.SMPAgent[float64, dynamics.HKParams]{CurOpinion: .1, NextOpinion: .9}
	for _, counts := range [][2]int{{2, 2}, {0, 1}, {1, 0}, {0, 0}} {
		var observed model.FeedObservation[float64]
		observed.NeighborDiscordant = posts[:counts[0]]
		observed.RecommendedConcordant = posts[:counts[1]]
		feed(a, observed)
	}
	want := .04 / (8 * 2) * (.08 + .06) / 2
	if s.Eligible[0] != 1 || s.PositiveJ[0] != 2 || s.PositiveV[0] != 2 ||
		s.CellCount[2] != 4 || s.CellSumJ[2] != 3 || s.CellSumJ2[2] != 5 ||
		s.CellEligible[2] != 1 || s.CellPositiveJ[2] != 2 || s.CellPositiveV[2] != 2 ||
		!slices.Equal(s.JHistogram, []int{2, 1, 1}) ||
		math.Abs(s.ListExpected[0]-want) > 1e-15 || s.CellListExpected[2] != s.ListExpected[0] {
		t.Fatalf("incorrect old-state observations: %+v", s)
	}
}

func TestRelaxationObserverPreservesPathsAndRecordsRealBudgets(t *testing.T) {
	for _, rule := range []string{"hk", "deffuant"} {
		for _, rec := range []string{"random", "opinion_random"} {
			t.Run(rule+"/"+rec, func(t *testing.T) {
				task := relaxationTestTask(t, 20, 8)
				task.MicroscopicInitial.ClipMinimum, task.MicroscopicInitial.ClipMaximum = -1, 1
				task.Request.Population = 30
				task.Request.Dynamics.Type, task.Request.Dynamics.RewiringRate = rule, .4
				task.Request.Recommender.Type, task.Request.Recommender.Steepness = rec, 4
				for step := 2; step < task.Request.Steps; step++ {
					task.SnapshotSteps = append(task.SnapshotSteps, step)
				}
				result, err := runMicro(task)
				if err != nil {
					t.Fatal(err)
				}
				task.Relaxation, task.MicroStopping = nil, nil
				plain, err := runMicro(task)
				if err != nil {
					t.Fatal(err)
				}
				s := result.Relaxation
				if len(s.Eligible) != 20 || len(s.CellEligible) != 8*5 || len(s.JHistogram) != 20*3 ||
					result.InitialHash != plain.InitialHash || result.Frames[20].Rewires == 0 {
					t.Fatal("incorrect observation window, hash or missing rewires")
				}
				for step, f := range result.Frames {
					g := plain.Frames[step]
					if f.ExactNodeEnergy != g.ExactNodeEnergy || math.Abs(f.ExactEdgeEnergy-g.ExactEdgeEnergy) > 1e-13 ||
						f.Rewires != g.Rewires || !slices.Equal(f.Edge, g.Edge) {
						t.Fatalf("instrumentation changed trajectory at step %d", step)
					}
					if math.Abs(f.BudgetRewire+f.BudgetMotion-f.ExactEdgeEnergy+result.Frames[0].ExactEdgeEnergy) > 1e-13 {
						t.Fatalf("unbalanced budget at step %d", step)
					}
					if step == 0 {
						continue
					}
					old := result.Frames[step-1]
					if f.Rewires-old.Rewires > s.Eligible[step-1] {
						t.Fatalf("more rewires than eligible receivers at step %d", step)
					}
					frozen := 0.0
					for i, v := range f.MicroscopicTargets {
						d := math.Min(.4, math.Abs(old.MicroscopicOpinions[i/2]-old.MicroscopicOpinions[v]))
						frozen += d * d / 2 / 60
					}
					if math.Abs(frozen-old.ExactEdgeEnergy-(f.BudgetRewire-old.BudgetRewire)) > 1e-13 {
						t.Fatalf("incorrect committed replacement budget at step %d", step)
					}
				}
			})
		}
	}
}

func TestRelaxationNaturalMinimumAndBinaryRecording(t *testing.T) {
	task := relaxationTestTask(t, 24000, 70)
	result, err := runMicro(task)
	if err != nil {
		t.Fatal(err)
	}
	if result.Stopping.ExecutedSteps != 70 || result.Stopping.StopReason != "halt" ||
		len(result.Frames) != 71 || len(result.Relaxation.StableSteps) != 70 ||
		len(result.Frames[2].MicroscopicOpinions) != 0 || len(result.Frames[70].MicroscopicTargets) != 16 {
		t.Fatalf("incorrect natural stop or sparse snapshots: %+v", result.Stopping)
	}
	var buffer bytes.Buffer
	if err := encodeBinary(&buffer, result.Frames[70]); err != nil {
		t.Fatal(err)
	}
	var row map[string]msgpack.RawMessage
	if err := msgpack.NewDecoder(&buffer).Decode(&row); err != nil {
		t.Fatal(err)
	}
	for _, field := range []string{"budget_rewire", "budget_motion", "microscopic_targets", "microscopic_opinions"} {
		if row[field] == nil {
			t.Fatalf("lost %s in compact binary transport", field)
		}
	}
	task.Request.Steps++
	if _, err := runMicro(task); err == nil {
		t.Fatal("accepted invalid relaxation cap")
	}
}

func TestRelaxationPredictionRetainsOffGridTerminal(t *testing.T) {
	for _, method := range []string{"measure", "measure_moving"} {
		task := relaxationTestTask(t, 100, 1)
		task.Kind, task.Budgets, task.MicroStopping = "pair_only", true, nil
		task.Relaxation = &relaxationOptions{Eligibility: "finite"}
		task.Request.Dynamics.OpinionMethod = method
		steps, err := protocol.EncodeFloat64([]float64{0, 1, 100}, 3)
		if err != nil {
			t.Fatal(err)
		}
		task.Request.Snapshots = kinetic.SnapshotsConfig{Rho: true, Edge: true, RecordSteps: steps}
		if method == "measure_moving" {
			task.Request.ConfidenceMode = "actual_support"
		}
		task.Request.Stopping = kinetic.StoppingConfig{Mode: "state_and_energy", CheckEvery: 1,
			MinimumSteps: 3, PatienceSteps: 2, StateL1Tolerance: 3, EnergyAbsoluteTolerance: 1}
		result, err := runMicro(task)
		if err != nil {
			t.Fatal(err)
		}
		end := result.Pair.Frames[len(result.Pair.Frames)-1]
		if end.NodeEnergy == nil || end.EdgeEnergy == nil || end.ReferenceEnergy != nil ||
			end.Variance != nil || end.Discordant != nil || end.Velocity != nil ||
			end.NodePotential != nil || end.EdgePotential != nil || result.Pair.Polarization != nil || result.Pair.Homophily != nil {
			t.Fatal("unexpected relaxation observation set")
		}
		if !result.Pair.Diagnostics.Converged || end.Step >= 100 || end.Step <= 1 ||
			end.EligibleFraction == nil || len(end.Rho) == 0 || len(end.Edge) == 0 ||
			(method == "measure_moving" && len(end.Positions) == 0) {
			t.Fatalf("missing early terminal prediction: %+v", end)
		}
	}
}
