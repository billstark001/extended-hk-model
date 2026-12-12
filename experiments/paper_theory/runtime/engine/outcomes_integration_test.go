package main

import (
	"reflect"
	"testing"

	"gonum.org/v1/gonum/graph/simple"
	"smp/simulation"
)

func TestMicroOutcomeRecordingPreservesModelOpinionsAndGraph(t *testing.T) {
	for _, rule := range []string{"hk", "deffuant"} {
		t.Run(rule, func(t *testing.T) {
			task := Task{Selection: "weighted", MicroOptions: &microOptions{PostRetainCount: 1}}
			task.Request.Population, task.Request.OutDegree, task.Request.RecommendationCount = 20, 3, 4
			task.Request.Steps = 10
			task.Request.Dynamics.Type = rule
			task.Request.Dynamics.Tolerance, task.Request.Dynamics.Influence, task.Request.Dynamics.RewiringRate = .4, .2, .4
			task.Request.Recommender.Type = "opinion_random"
			task.Request.Recommender.OpinionTolerance, task.Request.Recommender.Steepness = .4, 4
			makeScenario := func() *simulation.Scenario {
				graph := simple.NewDirectedGraph()
				opinions := make([]float64, 20)
				for i := range opinions {
					opinions[i] = -.19 + float64(i)*.02
					graph.AddNode(simple.Node(i))
				}
				for i := range opinions {
					for j := 1; j <= 3; j++ {
						graph.SetEdge(graph.NewEdge(graph.Node(int64(i)), graph.Node(int64((i+j)%20))))
					}
				}
				scenario, err := makeMicro(task, opinions, graph, 24000)
				if err != nil {
					t.Fatal(err)
				}
				return scenario
			}
			baseline, observed := makeScenario(), makeScenario()
			outcome, err := newMicroOutcome(&MicroOutcomeProtocol{Schema: "finite-account-outcomes-v1", DiameterTolerance: .01, CertifySeparation: true}, .4, .2, 10)
			if err != nil {
				t.Fatal(err)
			}
			for step := 0; step <= 10; step++ {
				if err := outcome.observe(step, .2, .4, observed.Model.GetOpinions()); err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(baseline.Model.GetOpinions(), observed.Model.GetOpinions()) {
					t.Fatalf("instrumentation changed actual opinions at step %d", step)
				}
				if step < 10 {
					a, _ := baseline.Step()
					b, _ := observed.Step()
					if a != b {
						t.Fatalf("instrumentation changed rewires at step %d", step)
					}
				}
			}
			a, err := baseline.Snapshot()
			if err != nil {
				t.Fatal(err)
			}
			b, err := observed.Snapshot()
			if err != nil {
				t.Fatal(err)
			}
			x, err := simulation.InspectFloat64Checkpoint(a)
			if err != nil {
				t.Fatal(err)
			}
			y, err := simulation.InspectFloat64Checkpoint(b)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(x.Graph, y.Graph) {
				t.Fatal("instrumentation changed the graph")
			}
			if len(outcome.Extrema) != 11 {
				t.Fatal("every-opportunity extrema were not retained")
			}
		})
	}
}
