import random
from math import pi

from sciax import argument, array, arrays, derivative, exp, jit, mean, nn, sin, tanh


def main() -> None:
    print("--- Heat Equation Example ---\n")
    # Solve ∂u/∂t = k ∂²u/∂x² for x and t between 0 and 1, where
    # u(x, 0) = sin(πx) at the start and u(0, t) = u(1, t) = 0 at both ends,
    # and find the unknown k from noisy measurements of u

    # 1. Build the network as a function of one point (x, t)
    p = argument(0, shape=2)
    x, t = p
    layer1 = nn.linear(p, 16)
    layer2 = nn.linear(tanh(layer1), 16)
    layer3 = nn.linear(tanh(layer2), 1)
    network = layer3[0]
    nn.init(network, seed=0)

    # 2. Write the solution so that it always has the right values at the start and
    # at both ends, where the second term is zero
    u = sin(pi * x) + t * x * (1 - x) * network

    # 3. Write the equation, which the solution satisfies where the residual is zero
    k = array(0.0)
    residual = derivative(u, wrt=t) - k * derivative(derivative(u, wrt=x), wrt=x)

    # 4. Take measurements at random points, using the exact solution for the true k
    true_k = 0.1
    exact = exp(-true_k * pi**2 * t) * sin(pi * x)
    random.seed(0)
    measured_points = array([[random.random(), random.random()] for _ in range(50)])
    measured_values = array(
        [value + random.gauss(0, 0.01) for value in exact(measured_points).tolist()]
    )

    # 5. Write the loss, which is small if u satisfies the equation on a grid of points
    # and matches the measurements. The equation has a low weight because the loss is
    # very sensitive to k, and training would be unstable otherwise
    grid = argument(0)  # all points where the equation is checked
    places = argument(1)  # all points where u was measured
    values = argument(2)  # the measured values of u
    loss = 0.02 * mean(residual(grid) ** 2) + mean((u(places) - values) ** 2)
    grid_points = array([[i / 20, j / 20] for i in range(21) for j in range(21)])
    data = (grid_points, measured_points, measured_values)

    # 6. Minimize it with respect to the weights and k
    params = arrays(residual)
    grad = jit(derivative(loss, wrt=params))
    learning_rate = 1.0

    for epoch in range(6001):
        if epoch % 1000 == 0:
            print(f"Epoch {epoch:04d} -> Loss: {loss(*data):.6f}, k: {k.value:.4f}")
        for param, g in zip(params, grad(*data)):
            param -= learning_rate * g

    print(f"\nFound k = {k.value:.4f} (Expected {true_k})")

    # 7. Compare with the exact solution
    print("\n--- Solution at x = 0.5 ---")
    for time in (0.0, 0.25, 0.5, 0.75, 1.0):
        point = [0.5, time]
        print(f"t = {time:.2f} => u = {u(point):.4f} (Expected {exact(point):.4f})")


if __name__ == "__main__":
    main()
