package main

import "math"

// Earth's standard gravitational parameter in m^3/s^2
const EarthMu = 3.986004418e14

type Vector3 [3]float64
type State [6]float64 // [rx, ry, rz, vx, vy, vz], in m and m/s
type Matrix6 [6][6]float64
type InputMatrix [6][3]float64

// TwoBodyModel describes central gravity with acceleration input for either spacecraft.
// Inputs are assumed finite, with Mu > 0 and nonzero position.
type TwoBodyModel struct {
	Mu float64 // gravitational parameter, m^3/s^2
}

// LTVSystem represents Eq. (3): delta_x_dot = A(t)*delta_x + B*u.
// Recompute A along the nominal trajectory; B is constant.
type LTVSystem struct {
	A Matrix6
	B InputMatrix
}

// Derivative implements Eq. (2): x_dot = [v; -mu*r/|r|^3 + u].
// Use u=0 to propagate the nominal trajectory.
func (m TwoBodyModel) Derivative(x State, u Vector3) State {
	radius := math.Hypot(math.Hypot(x[0], x[1]), x[2])
	factor := m.Mu / radius / radius / radius
	var dx State
	for i := 0; i < 3; i++ {
		dx[i] = x[i+3]
		dx[i+3] = -factor*x[i] + u[i]
	}
	return dx
}

// Linearize evaluates the Jacobians at the current uncontrolled nominal state:
// A = [0 I; G 0], G = mu/|r|^3 * (3*r*r^T/|r|^2 - I), B = [0; I].
func (m TwoBodyModel) Linearize(nominal State) LTVSystem {
	radius := math.Hypot(math.Hypot(nominal[0], nominal[1]), nominal[2])
	factor := m.Mu / radius / radius / radius
	var system LTVSystem
	for i := 0; i < 3; i++ {
		system.A[i][i+3] = 1
		system.B[i+3][i] = 1
		for j := 0; j < 3; j++ {
			system.A[i+3][j] = 3 * factor * (nominal[i] / radius) * (nominal[j] / radius)
			if i == j {
				system.A[i+3][j] -= factor
			}
		}
	}
	return system
}

// Derivative evaluates delta_x_dot = A(t)*delta_x + B*u.
func (s LTVSystem) Derivative(delta State, u Vector3) State {
	var dx State
	for i := range dx {
		for j := range delta {
			dx[i] += s.A[i][j] * delta[j]
		}
		for j := range u {
			dx[i] += s.B[i][j] * u[j]
		}
	}
	return dx
}
