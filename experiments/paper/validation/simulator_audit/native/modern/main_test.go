package main

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"
)

func TestNaturalStopAndActualInitialCertificate(t *testing.T) {
	r := request{Schema: 1, Fixture: fixture{Nodes: []int64{0, 1, 2}, Edges: [][2]int64{{0, 1}}, Opinions: []float64{0, 0, 0}},
		Seed1: "0x1", Seed2: "0x2", Alpha: .05, Q: .05, P: .1, Epsilon: .45, Policy: "OpinionM9", MaxSteps: 100, Cadence: 1}
	input, _ := json.Marshal(r)
	var output bytes.Buffer
	if err := run(bytes.NewReader(input), &output); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(output.String()), "\n")
	if len(lines) != 63 {
		t.Fatalf("expected initial +61 updates +done, got %d", len(lines))
	}
	var first struct {
		Initial initial           `json:"initial"`
		RNG     map[string]string `json:"initial_rng"`
	}
	if err := json.Unmarshal([]byte(lines[0]), &first); err != nil {
		t.Fatal(err)
	}
	if len(first.Initial.Nodes) != 3 || len(first.Initial.Posts) != 3 || len(first.RNG) != 6 {
		t.Fatal("incomplete physical/RNG certificate")
	}
	var done struct {
		Step   int    `json:"stop_step"`
		Reason string `json:"stop_reason"`
	}
	json.Unmarshal([]byte(lines[len(lines)-1]), &done)
	if done.Step != 61 || done.Reason != "natural_stop" {
		t.Fatalf("wrong stop: %+v", done)
	}
}

func TestValidationRejectsMissingNodesAndDuplicateEdges(t *testing.T) {
	r := request{Schema: 1, Fixture: fixture{Nodes: []int64{0, 2}, Opinions: []float64{0, 0}}, Policy: "OpinionM9", MaxSteps: 1, Cadence: 1, Epsilon: .45}
	if validate(r) == nil {
		t.Fatal("noncontiguous IDs accepted")
	}
	r.Fixture.Nodes = []int64{0, 1}
	r.Fixture.Edges = [][2]int64{{0, 1}, {0, 1}}
	if validate(r) == nil {
		t.Fatal("duplicate edge accepted")
	}
}
