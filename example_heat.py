from math import pi

from sciax import argument, array, arrays, derivative, exp, jit, mean, nn, sin, tanh


def main() -> None:
    print("--- Heat Equation Example ---\n")
    # Solve ∂u/∂t = k ∂²u/∂x² for x and t between 0 and 1, where
    # u(x, 0) = sin(πx) at the start and u(0, t) = u(1, t) = 0 at both ends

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
    k = 0.1
    residual = derivative(u, wrt=t) - k * derivative(derivative(u, wrt=x), wrt=x)

    # 4. Minimize the residual on a grid of points
    P = argument(0)
    loss = mean(residual(P) ** 2)
    params = arrays(network)
    grad = jit(derivative(loss, wrt=params))
    points = array([[i / 20, j / 20] for i in range(21) for j in range(21)])
    learning_rate = 0.5

    for epoch in range(2001):
        if epoch % 500 == 0:
            print(f"Epoch {epoch:04d} -> Loss: {loss(points):.6f}")
        for param, g in zip(params, grad(points)):
            param -= learning_rate * g

    # 5. Compare with the exact solution
    exact = exp(-k * pi**2 * t) * sin(pi * x)
    print("\n--- Solution at x = 0.5 ---")
    for time in (0.0, 0.25, 0.5, 0.75, 1.0):
        point = [0.5, time]
        print(f"t = {time:.2f} => u = {u(point):.4f} (Expected {exact(point):.4f})")


if __name__ == "__main__":
    main()
