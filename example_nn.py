from sciax import (
    array, coordinates, derivative, init, jit, linear, mean, relu, sigmoid,
)


def main() -> None:
    print("--- Symbolic Neural Network Example ---\n")

    # 1. Define dataset (XOR problem)
    X = array([[0, 0], [0, 1], [1, 0], [1, 1]])
    Y = array([[0], [1], [1], [0]])

    # 2. Build the network as a function of one input point
    x = coordinates(2)
    layer1 = linear(x, 8)
    layer2 = linear(relu(layer1), 1)
    model = sigmoid(layer2)
    init(model, seed=42)

    # 3. Minimize the loss with respect to the weights, which the model then uses
    loss = lambda X, Y: mean((model(X) - Y) ** 2)
    params = [layer1.w, layer1.b, layer2.w, layer2.b]
    grad = derivative(loss, wrt=params)
    learning_rate = 0.5

    @jit
    def step():
        for p, g in zip(params, grad(X, Y)):
            p -= learning_rate * g

    for epoch in range(1000):
        if epoch % 200 == 0:
            print(f"Epoch {epoch:04d} -> Loss: {float(loss(X, Y)):.4f}")
        step()

    print("\n--- Final Model ---")
    for point, prediction, expected in zip(X.value, model(X).value, Y.value):
        print(f"Input: {point.tolist()} => Model predicts: {prediction[0]:.4f} (Expected {expected[0]})")


if __name__ == "__main__":
    main()
