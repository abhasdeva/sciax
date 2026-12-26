from sciax import argument, array, derivative, jit, mean, nn


def main() -> None:
    print("--- Symbolic Neural Network Example ---\n")

    # 1. Define dataset (XOR problem)
    inputs = array([[0, 0], [0, 1], [1, 0], [1, 1]])
    targets = array([[0], [1], [1], [0]])

    # 2. Build the network as a function of one input point
    x = argument(0, shape=2)
    layer1 = nn.linear(x, 8)
    layer2 = nn.linear(nn.relu(layer1), 1)
    model = nn.sigmoid(layer2)
    nn.init(model, seed=42)

    # 3. Write the loss as a function of a whole dataset
    X = argument(0)
    Y = argument(1)
    loss = mean((model(X) - Y) ** 2)

    # 4. Minimize it with respect to the weights, which the model then uses
    params = [layer1.w, layer1.b, layer2.w, layer2.b]
    grad = jit(derivative(loss, wrt=params))
    learning_rate = 0.5

    for epoch in range(1000):
        if epoch % 200 == 0:
            print(f"Epoch {epoch:04d} -> Loss: {loss(inputs, targets):.4f}")
        for p, g in zip(params, grad(inputs, targets)):
            p -= learning_rate * g

    print("\n--- Final Model ---")
    for point, prediction, expected in zip(inputs.value, model(inputs), targets.value):
        print(f"Input: {point.tolist()} => Model predicts: {prediction[0]:.4f} (Expected {expected[0]})")


if __name__ == "__main__":
    main()
