import torch
import torch.nn as nn
import torch.nn.functional as F


class FaultLSTM(nn.Module):
    def __init__(self, input_size: int = 20, hidden_size: int = 32, num_layers: int = 1):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.lstm(x)
        logits = self.head(hidden)
        return logits.squeeze(-1)


def fault_loss(logits: torch.Tensor, labels: torch.Tensor, pos_weight: float | None = None) -> torch.Tensor:
    weight = None if pos_weight is None else torch.tensor(pos_weight, dtype=logits.dtype, device=logits.device)
    return F.binary_cross_entropy_with_logits(logits, labels, pos_weight=weight)


def save_fault_checkpoint(model: FaultLSTM, path, input_size: int, hidden_size: int, num_layers: int) -> None:
    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(
        {
            "model_state_dict": state_dict,
            "input_size": input_size,
            "hidden_size": hidden_size,
            "num_layers": num_layers,
        },
        path,
    )


def load_fault_checkpoint(checkpoint_path, device: str = "auto") -> FaultLSTM:
    from aidic.device import get_device

    device = get_device(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = FaultLSTM(
        input_size=checkpoint["input_size"],
        hidden_size=checkpoint["hidden_size"],
        num_layers=checkpoint["num_layers"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device)


class FaultLSTMEnsemble:
    def __init__(self, members: list[FaultLSTM]):
        self.members = members

    def predict_proba(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            probas = torch.stack([torch.sigmoid(member(x)) for member in self.members])
        mean_proba = probas.mean(dim=0)
        std_proba = probas.std(dim=0, unbiased=False)
        return mean_proba, std_proba
