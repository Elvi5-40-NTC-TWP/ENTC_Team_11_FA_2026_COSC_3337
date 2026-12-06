class DynamicMLP(nn.Module):
    def __init__(self, num_inputs: int, num_hidden_layers: int, nodes_per_layer: int):
        super().__init__()
        if num_hidden_layers not in (1, 2, 3):
            raise ValueError("num_hidden_layers must be 1, 2, or 3.")

        layers = []
        in_features = num_inputs
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(in_features, nodes_per_layer))
            layers.append(nn.ReLU())
            in_features = nodes_per_layer

        # Regression output layer (1 continuous target: charges)
        layers.append(nn.Linear(in_features, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)