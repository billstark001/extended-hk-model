package main

import (
	"fmt"
	"math"
	"sort"
)

// MicroOutcomeProtocol changes observation only. It never stops or alters a run.
// The bounded certificate is restricted by runMicro to no-history/no-noise HK/DD.
type MicroOutcomeProtocol struct {
	Schema            string  `json:"schema"`
	DiameterTolerance float64 `json:"diameter_tolerance"`
	CertifySeparation bool    `json:"certify_separation"`
}

type MicroExtrema struct {
	Step       int     `json:"step"`
	Time       float64 `json:"time"`
	Tau        float64 `json:"tau"`
	Minimum    float64 `json:"minimum"`
	Maximum    float64 `json:"maximum"`
	Diameter   float64 `json:"diameter"`
	LargestGap float64 `json:"largest_gap"`
}

type MicroOutcome struct {
	TerminalVariance  float64              `json:"terminal_variance"`
	Protocol          MicroOutcomeProtocol `json:"protocol"`
	HorizonTau        float64              `json:"horizon_tau"`
	ConsensusStep     *int                 `json:"consensus_step"`
	SeparationStep    *int                 `json:"separation_step"`
	TerminalReason    string               `json:"terminal_reason"`
	Extrema           []MicroExtrema       `json:"extrema"`
	StrictEvent       string               `json:"strict_event"`
	ObservationPolicy string               `json:"observation_policy"`
}

func newMicroOutcome(p *MicroOutcomeProtocol, epsilon, alpha float64, steps int) (*MicroOutcome, error) {
	if p == nil {
		return nil, nil
	}
	if p.Schema != "finite-account-outcomes-v1" || math.IsNaN(alpha) || math.IsInf(alpha, 0) || alpha <= 0 || steps < 1 || math.IsNaN(p.DiameterTolerance) || math.IsInf(p.DiameterTolerance, 0) || p.DiameterTolerance <= 0 || p.DiameterTolerance >= epsilon {
		return nil, fmt.Errorf("outcome protocol requires finite-account-outcomes-v1 and 0 < diameter_tolerance < epsilon")
	}
	return &MicroOutcome{Protocol: *p, HorizonTau: alpha * float64(steps),
		TerminalReason: "administrative_horizon", StrictEvent: "max(x)-min(x) < diameter_tolerance",
		ObservationPolicy: "every opportunity, including the exact initial state; never stop at an energy/state plateau"}, nil
}

func (o *MicroOutcome) observe(step int, alpha, epsilon float64, opinions []float64) error {
	if o == nil {
		return nil
	}
	if len(opinions) == 0 {
		return fmt.Errorf("outcome observation requires actual accounts")
	}
	minimum, maximum := opinions[0], opinions[0]
	for _, x := range opinions {
		if math.IsNaN(x) || math.IsInf(x, 0) || x < -1 || x > 1 {
			return fmt.Errorf("nonfinite or out-of-domain microscopic outcome opinion")
		}
		minimum, maximum = math.Min(minimum, x), math.Max(maximum, x)
	}
	gap := 0.0
	if o.Protocol.CertifySeparation {
		ordered := append([]float64(nil), opinions...)
		sort.Float64s(ordered)
		for i := 1; i < len(ordered); i++ {
			gap = math.Max(gap, ordered[i]-ordered[i-1])
		}
	}
	f := MicroExtrema{Step: step, Time: float64(step), Tau: alpha * float64(step), Minimum: minimum, Maximum: maximum, Diameter: maximum - minimum, LargestGap: gap}
	o.Extrema = append(o.Extrema, f)
	if o.ConsensusStep == nil && f.Diameter < o.Protocol.DiameterTolerance {
		value := step
		o.ConsensusStep = &value
	}
	if o.SeparationStep == nil && o.Protocol.CertifySeparation && gap > epsilon {
		value := step
		o.SeparationStep = &value
	}
	return nil
}
