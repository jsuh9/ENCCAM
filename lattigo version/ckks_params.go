package main

import "github.com/tuneinsight/lattigo/v6/schemes/ckks"

// ckks128Parameters is the published initialization example, not the CAM experiment.
func ckks128Parameters() ckks.Parameters {
	p, err := ckks.NewParametersFromLiteral(ckks.ExampleParameters128BitLogN14LogQP438)
	must(err)
	return p
}
