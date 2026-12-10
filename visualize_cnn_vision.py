"""Render "what the CNN sees" images for one of this project's trained models.

Zeiler & Fergus (2014) style diagnostics - occlusion sensitivity, gradient
saliency, deconvnet reconstruction - for a model under models/latest/, on a
frame the trained agent itself reached by playing the scenario.

The visualization techniques are NOT implemented here: they're consumed,
unmodified, from the separate visualize_NNs_VC_ project's
visualize_cnn_diagnostics.py (loaded read-only by file path at runtime, see
load_diagnostics). This script only supplies the DOOM-specific parts that
project knows nothing about:
  - resolving a scenario key to its env factory and model file,
  - letting the trained agent play up to the captured frame (--warmup-steps),
  - naming each action by its ViZDoom buttons (ATTACK, MOVE_LEFT, ...).

    python visualize_cnn_vision.py --scenario defend_the_line --warmup-steps 30
    python visualize_cnn_vision.py --scenario basic --technique occlusion saliency
    python visualize_cnn_vision.py --scenario doom_E1M1 --warmup-steps 200

Default output: docs/cnn_vision/<scenario>/. Location of the other project:
--viz-repo, else $VISUALIZE_NNS_REPO, else the sibling folder
../visualize_NNs_VC_. Single-process (one env, CPU by default), so it can
run alongside training. basic_audio (screen+audio Dict observation) isn't
supported - the diagnostics assume a pure stacked-frame CNN input.
"""

import argparse
import importlib
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

import model_io

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_VIZ_REPO = PROJECT_ROOT.parent / "visualize_NNs_VC_"
DIAGNOSTICS_FILE = "visualize_cnn_diagnostics.py"
N_STACK = 4  # matches train_common's VecFrameStack(n_stack=4)


def load_diagnostics(viz_repo: Path):
    """Imports visualize_NNs_VC_/visualize_cnn_diagnostics.py as a module by
    file path - no sys.path change and nothing copied, so that project stays
    the single, unmodified source of the techniques."""
    path = viz_repo / DIAGNOSTICS_FILE
    if not path.is_file():
        sys.exit(
            f"Can't find {path}.\nThis script uses the separate visualize_NNs_VC_ project. "
            "Clone it next to this repo, or pass --viz-repo / set VISUALIZE_NNS_REPO."
        )
    spec = importlib.util.spec_from_file_location("visualize_cnn_diagnostics", path)
    module = importlib.util.module_from_spec(spec)
    # Don't leave a __pycache__/ behind in the other project's folder.
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def resolve_scenario(scenario: str, skill: int):
    """Scenario key (model_io's keys, or doom_<MAP>) -> (env factory, its
    kwargs, model path). Same key scheme as export_model.py / ablation.py."""
    if scenario == "basic_audio":
        sys.exit("basic_audio isn't supported (Dict screen+audio observation, not a pure CNN input).")
    model_path = model_io.resolve_model_path(scenario)
    if scenario.startswith("doom_"):
        from envs.doom_level_env import make_doom_level_env

        return make_doom_level_env, {"map_id": scenario[len("doom_"):].upper(), "skill": skill}, model_path
    module = importlib.import_module(f"envs.{scenario}_env")
    return getattr(module, f"make_{scenario}_env"), {}, model_path


def action_labels(env) -> list[str]:
    """Button names per Discrete action index, from the ViZDoom gymnasium
    wrapper's button_map (one 0/1 vector per action)."""
    unwrapped = env.unwrapped
    names = [b.name for b in unwrapped.game.get_available_buttons()]
    return [
        "+".join(names[i] for i, pressed in enumerate(vec[: len(names)]) if pressed) or "NOOP"
        for vec in unwrapped.button_map
    ]


def capture_agent_frame(diag, make_env_fn, env_kwargs: dict, warmup_steps: int, seed: int):
    """Plays the scenario with the trained policy's own (argmax =
    deterministic) actions for warmup_steps steps and returns the stacked
    observation it is then looking at, as (n_stack, H, W) uint8-range floats
    - exactly what the policy sees, via the same env + VecFrameStack as
    training - plus the per-action button labels."""
    vec_env = DummyVecEnv([lambda: make_env_fn(render_mode=None, **env_kwargs)])
    labels = action_labels(vec_env.envs[0])
    vec_env = VecFrameStack(vec_env, n_stack=N_STACK)
    vec_env.seed(seed)
    device = next(diag.parameters()).device
    try:
        obs = vec_env.reset()
        for _ in range(warmup_steps):
            x = torch.from_numpy(np.transpose(obs, (0, 3, 1, 2)).astype(np.float32) / 255.0).to(device)
            with torch.no_grad():
                logits, _ = diag(x)
            obs, _, dones, _ = vec_env.step([int(torch.argmax(logits[0]))])
            if dones[0]:
                obs = vec_env.reset()
    finally:
        vec_env.close()
    return np.transpose(obs[0], (2, 0, 1)).astype(np.float32), labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", required=True,
                        help="Scenario key: basic, deadly_corridor, defend_the_line, health_gathering, ... or doom_<MAP>.")
    parser.add_argument("--model", default=None, help="Model .zip (default: the scenario's models/latest/ file).")
    parser.add_argument("--warmup-steps", type=int, default=N_STACK,
                        help="Agent steps to play before capturing the frame (default 4). Raise it to capture "
                             "mid-episode, e.g. once enemies are on screen.")
    parser.add_argument("--seed", type=int, default=0, help="Env seed; same seed + model = same frame (default 0).")
    parser.add_argument("--skill", type=int, default=3, help="Doom skill for doom_<MAP> scenarios.")
    parser.add_argument("--technique", nargs="+", default=["deconv", "occlusion", "saliency"],
                        choices=["deconv", "occlusion", "saliency", "guided"])
    parser.add_argument("--layer", type=int, default=2, choices=[0, 1, 2],
                        help="Conv layer for deconv (0=8x8, 1=4x4, 2=3x3; default 2).")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--out-dir", default=None, help="Default: docs/cnn_vision/<scenario>/.")
    parser.add_argument("--viz-repo", default=os.environ.get("VISUALIZE_NNS_REPO", str(DEFAULT_VIZ_REPO)),
                        help="Path to the visualize_NNs_VC_ project (default: $VISUALIZE_NNS_REPO or ../visualize_NNs_VC_).")
    args = parser.parse_args()

    diagnostics = load_diagnostics(Path(args.viz_repo))
    make_env_fn, env_kwargs, default_model = resolve_scenario(args.scenario, args.skill)
    model_path = Path(args.model) if args.model else default_model
    if not model_path.exists():
        sys.exit(f"No model at {model_path} - train {args.scenario} first.")
    out_dir = Path(args.out_dir or PROJECT_ROOT / "docs" / "cnn_vision" / args.scenario)
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    diag, _, n_actions = diagnostics.build_from_saved_model(str(model_path), device=args.device)
    raw, labels = capture_agent_frame(diag, make_env_fn, env_kwargs, args.warmup_steps, args.seed)
    if len(labels) != n_actions:
        labels = [f"action {i}" for i in range(n_actions)]  # model/env mismatch
    frame01 = diagnostics.to_frame01(raw).to(args.device)

    with torch.no_grad():
        logits, value = diag(frame01.unsqueeze(0))
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    top = int(probs.argmax())
    print(f"{args.scenario}: {model_path} after {args.warmup_steps} agent steps (seed {args.seed})")
    print(f"  picks {labels[top]} (P={probs[top]:.3f}), value {value.item():.1f}; "
          + ", ".join(f"{name} {p:.3f}" for name, p in zip(labels, probs)))

    frame_cpu = frame01.cpu()
    if "deconv" in args.technique:
        channel, _ = diagnostics.strongest_channel(diag, frame01, args.layer)
        result = diagnostics.deconv_reconstruct(diag, frame01, args.layer, channel)
        diagnostics.plot_deconv(result, frame_cpu, args.layer, channel, out_dir / f"deconv_layer{args.layer}_ch{channel}.png")
    if "occlusion" in args.technique:
        result = diagnostics.occlusion_sensitivity(diag, frame01)
        diagnostics.plot_occlusion(result, frame_cpu, out_dir / "occlusion.png", action_labels=labels)
    for technique, guided in (("saliency", False), ("guided", True)):
        if technique in args.technique:
            result = diagnostics.saliency_map(diag, frame01, target="action", guided=guided)
            # plot_saliency titles by index ("<tag>: action 2"); carry the
            # button name in the tag instead of changing the other project.
            tag = f"{technique} ({labels[result['action_idx']]})"
            diagnostics.plot_saliency(result, frame_cpu, out_dir / f"{technique}_action.png", tag)
    print(f"Images in {out_dir}")


if __name__ == "__main__":
    main()
