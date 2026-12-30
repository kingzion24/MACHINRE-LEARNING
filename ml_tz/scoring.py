"""One way to report a score, so every example is compared with a simple guess."""

RESULTS = []


def report(measure: str, model: float, simple: float, simple_name: str,
           better: str = "higher", unit: str = "") -> None:
    """Print the model's score next to the simple alternative it has to beat."""
    gain = (model - simple if better == "higher" else simple - model) / abs(simple)
    verdict = "about the same" if abs(gain) < 0.03 else "model wins" if gain > 0 else "simple way wins"

    def show(value):
        number = f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"
        return f"{number}{unit}" if unit == "%" else f"{number} {unit}".strip()

    width = max(len(simple_name), len("this model"))
    print(f"{measure} ({better} is better)")
    print(f"  {'this model':<{width}}  {show(model)}")
    print(f"  {simple_name:<{width}}  {show(simple)}")
    print(f"Verdict: {verdict}")
    RESULTS.append({"measure": measure, "better": better, "score": show(model),
                    "simple_name": simple_name, "simple": show(simple), "verdict": verdict})
