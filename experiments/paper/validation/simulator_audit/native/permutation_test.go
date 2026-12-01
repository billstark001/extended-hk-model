package audit_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"gonum.org/v1/gonum/graph/simple"
	"smp/dynamics"
	"smp/model"
	"smp/recsys"
	smprng "smp/rng"
)

func TestIDPermutationUniformity(t *testing.T) {
	const trials = 16000
	permutations := [][6]int64{{0, 1, 2, 3, 4, 5}, {5, 4, 3, 2, 1, 0}, {2, 5, 1, 4, 0, 3}}
	rows := []map[string]any{}
	defer func() {
		if root := os.Getenv("EHK_RANKED_AUDIT_OUTPUT"); root != "" {
			data, err := json.MarshalIndent(rows, "", "  ")
			if err != nil {
				t.Fatal(err)
			}
			if err = os.WriteFile(filepath.Join(root, "id-permutation.json"), data, 0600); err != nil {
				t.Fatal(err)
			}
		}
	}()
	for _, policy := range []string{"Opinion", "StructureCached", "StructureUncached"} {
		for index, ids := range permutations {
			t.Run(policy+string(rune('A'+index)), func(t *testing.T) {
				graph := simple.NewDirectedGraph()
				x := make([]float64, 6)
				inverse := map[int64]int{}
				for role, id := range ids {
					graph.AddNode(simple.Node(id))
					inverse[id] = role
				}
				for _, edge := range [][2]int{{0, 1}, {1, 2}, {1, 3}, {1, 4}, {1, 5}} {
					graph.SetEdge(graph.NewEdge(graph.Node(ids[edge[0]]), graph.Node(ids[edge[1]])))
				}
				params := &model.SMPModelParams[float64, dynamics.HKParams]{
					SMPModelPureParams: model.SMPModelPureParams{RecsysCount: 2, PostRetainCount: 0},
					RecsysFactory: func(m *model.SMPModel[float64, dynamics.HKParams]) model.SMPModelRecommendationSystem[float64, dynamics.HKParams] {
						if policy == "Opinion" {
							return recsys.NewOpinion(m, 0, nil)
						}
						return recsys.NewStructure(m, 0, nil, policy == "StructureCached", nil)
					},
				}
				m := model.NewSMPModel(graph, &x, params, &dynamics.HKParams{}, &dynamics.HK{},
					&model.CollectItemOptions{}, nil, smprng.MustNewPool(smprng.FixedSpec(73, 91)))
				m.CurStep = 1
				m.SetAgentCurPosts()
				m.Recsys.PostInit(nil)
				m.Recsys.PreStep()
				counts := [2][6]int{}
				for range trials {
					posts := m.Recsys.Recommend(m.Grid.AgentMap[ids[0]], map[int64]bool{ids[0]: true, ids[1]: true}, 2)
					if len(posts) != 2 || posts[0].AgentID == posts[1].AgentID {
						t.Fatal("invalid without-replacement query")
					}
					for position, post := range posts {
						role := inverse[post.AgentID]
						if role < 2 {
							t.Fatal("ineligible identity selected")
						}
						counts[position][role]++
					}
				}
				rows = append(rows, map[string]any{"policy": policy, "permutation": ids, "trials": trials, "counts": counts})
				for position := range 2 {
					for role := 2; role < 6; role++ {
						if count := counts[position][role]; count < 3700 || count > 4300 {
							t.Errorf("nonuniform tied selection: position=%d role=%d count=%d/16000", position, role, count)
						}
					}
				}
			})
		}
	}
}
