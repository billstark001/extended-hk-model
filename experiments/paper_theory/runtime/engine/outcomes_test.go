package main

import "testing"

func TestMicroOutcomeStrictEventsAndAllAccountSeparation(t *testing.T) {
	p := &MicroOutcomeProtocol{Schema: "finite-account-outcomes-v1", DiameterTolerance: .01, CertifySeparation: true}
	o, err := newMicroOutcome(p, .4, .02, 10)
	if err != nil {
		t.Fatal(err)
	}
	if err := o.observe(0, .02, .4, []float64{0, .01}); err != nil {
		t.Fatal(err)
	}
	if o.ConsensusStep != nil {
		t.Fatal("diameter equality is not a strict consensus event")
	}
	if err := o.observe(1, .02, .4, []float64{0, .009}); err != nil {
		t.Fatal(err)
	}
	if o.ConsensusStep == nil || *o.ConsensusStep != 1 || o.Extrema[1].Tau != .02 {
		t.Fatal("first exact opportunity event lost")
	}
	separated, _ := newMicroOutcome(p, .4, .02, 10)
	separated.observe(0, .02, .4, []float64{-.3, .3})
	if separated.SeparationStep == nil || *separated.SeparationStep != 0 {
		t.Fatal("strict all-account gap certificate lost")
	}
	boundary, _ := newMicroOutcome(p, .4, .02, 10)
	boundary.observe(0, .02, .4, []float64{0, .4})
	if boundary.SeparationStep != nil {
		t.Fatal("gap equality is not separation")
	}
	if _, err := newMicroOutcome(&MicroOutcomeProtocol{Schema: p.Schema, DiameterTolerance: .4}, .4, .02, 10); err == nil {
		t.Fatal("invalid event protocol accepted")
	}
	if _, err := newMicroOutcome(p, .4, 0, 10); err == nil {
		t.Fatal("zero scaled-time horizon accepted by the event protocol")
	}
}
