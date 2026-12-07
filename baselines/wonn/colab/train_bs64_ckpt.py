"""Train the official WONN maze model with TRUE batch 64 + runtime gradient checkpointing.

Reuses the official parser, model, optimizer/scheduler/EMA construction, loss and eval
code by import (no WONN repo file is modified or copied). Differences from official
maze/train.py, all confined to this wrapper:

  - TRUE batch 64: every trainloader batch (64, last one 4) is forwarded and
    backwarded in ONE piece, so the decoder's nn.BatchNorm2d layers
    (maze/wnet.py:270,280) see exactly the official batch statistics and their
    running_mean/running_var/num_batches_tracked get exactly ONE momentum update per
    optimizer step (identical to official).
  - Runtime gradient checkpointing of the recurrent Winfree steps: each
    WinfreeOscillatoryLayer.winfree_step is wrapped in torch.utils.checkpoint
    (use_reentrant=False, preserve_rng_state=True). This is a runtime monkeypatch of
    our own process only; the WONN repo is not modified. Memory effect only:
    the forward is recomputed during backward from the step-boundary tensors.
    BN correctness: the checkpointed region is winfree_step == self.coupling
    (attention + norm + ReLU, maze/wlayer.py:63-80). A guard refuses to run if a
    BatchNorm sits INSIDE that region (only possible with norm='bn', NOT our config):
    with the official norm='gn' the only BatchNorms are in the decoder
    (maze/wnet.py:270,280), which is OUTSIDE every checkpointed segment and is
    executed exactly once per forward -> running stats are never updated twice.
    Theta init noise (maze/wnet.py:329) is drawn in MazeWinfreeNet.feature, outside
    the checkpointed functions, once per forward exactly as official;
    preserve_rng_state=True additionally guarantees the RNG stream is not perturbed
    by recomputation.
  - fresh start (epoch 0) or resume from the newest checkpoint pair
    (checkpoint_latest.pth + ema_latest.pth, falling back to the highest
    checkpoint_<n>.pth + ema_<n>.pth) plus wrapper_state.pth (scheduler + RNG states).
    Official train.py has no resume; its end-of-run model.pth/ema_model.pth have no
    optimizer state.
  - --wall_budget_minutes N: stop cleanly after finishing the current epoch once
    elapsed > (N - margin) minutes, then write checkpoint + ema + epochs_done.txt.
  - checkpoints every --checkpoint_every epochs (official parser default 20) in the
    official save_checkpoint/save_ema formats (numbered + latest), plus model.pth /
    ema_model.pth at the end like the official final save.
  - updates run_record.json (wall time, epochs_done, resume count) at every checkpoint
    and at the end.

Usage:
  WONN/.venv/Scripts/python.exe wonn_tools/train_bs64_ckpt.py \
    --repo WONN --run_dir <abs out dir> \
    --wall_budget_minutes 420 --run_record <abs run_record.json> -- \
    <exact official train.py args, e.g. --exp_name w1 --epochs 9000 --batchsize 64 ...>
"""
import argparse
import glob
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone

import numpy as np


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def newest_glob(run_dir: str, pattern: str):
    best, best_n = None, -1
    for p in glob.glob(os.path.join(run_dir, pattern)):
        m = re.search(r"(\d+)\.pth$", os.path.basename(p))
        if m and int(m.group(1)) > best_n:
            best, best_n = p, int(m.group(1))
    return best


def update_run_record(path, session_seconds, epochs_done, resumed, peak_mem_gib=None, accounting=None):
    """Update run_record.json. Idempotent within a session: only the not-yet-written
    delta of this session's wall time (and a one-time resume increment) is added."""
    if not path:
        return
    if accounting is None:
        accounting = {"wall_written": 0.0, "resume_written": False}
    rec = {}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                rec = json.load(fh)
        except Exception as exc:
            print(f"run_record update: could not read {path}: {exc}", flush=True)
    delta = max(0.0, float(session_seconds) - accounting["wall_written"])
    accounting["wall_written"] = float(session_seconds)
    rec["train_wall_seconds_total"] = float(rec.get("train_wall_seconds_total", 0.0)) + delta
    rec["last_session_wall_seconds"] = float(session_seconds)
    rec["epochs_done"] = int(epochs_done)
    if resumed and not accounting["resume_written"]:
        rec["resume_count"] = int(rec.get("resume_count", 0)) + 1
        accounting["resume_written"] = True
    rec["last_update_utc"] = now_utc()
    if peak_mem_gib is not None:
        rec["gpu_peak_alloc_GiB"] = float(peak_mem_gib)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=2)


def enable_winfree_step_checkpointing(model, torch):
    """Runtime-only: wrap every WinfreeOscillatoryLayer.winfree_step in
    torch.utils.checkpoint (non-reentrant). Refuses to run if a BatchNorm layer would
    be inside a checkpointed segment (recomputation would update its running stats
    twice per step). With the official maze config (norm='gn') no BN can be there."""
    from torch.utils.checkpoint import checkpoint
    from maze.wlayer import WinfreeOscillatoryLayer

    patched = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, WinfreeOscillatoryLayer):
            continue
        for sub_name, sub in mod.named_modules():
            if isinstance(sub, torch.nn.modules.batchnorm._BatchNorm):
                raise RuntimeError(
                    f"BatchNorm '{name}.{sub_name}' lies INSIDE the checkpointed "
                    f"winfree_step region; recomputation would update its running "
                    f"stats twice per optimizer step. Refusing to run (norm='bn' is "
                    f"not supported by this wrapper)."
                )
        orig = mod.winfree_step  # bound method, captured before patching

        def make_step(orig_fn):
            def step(theta, omega):
                return checkpoint(orig_fn, theta, omega,
                                   use_reentrant=False, preserve_rng_state=True)
            return step

        mod.winfree_step = make_step(orig)
        patched += 1
    if patched == 0:
        raise RuntimeError("no WinfreeOscillatoryLayer found; nothing to checkpoint")
    return patched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="path to official WONN clone")
    ap.add_argument("--run_dir", required=True, help="our job dir (outside the WONN repo)")
    ap.add_argument("--wall_budget_minutes", type=float, default=None)
    ap.add_argument("--wall_margin_minutes", type=float, default=15.0)
    ap.add_argument("--run_record", default=None, help="run_record.json to update")
    ap.add_argument("--mem_fraction", type=float, default=1.0)
    known, rest = ap.parse_known_args()
    if rest and rest[0] == "--":
        rest = rest[1:]

    repo = os.path.abspath(known.repo)
    known.run_dir = os.path.abspath(known.run_dir)
    known.run_record = os.path.abspath(known.run_record) if known.run_record else None
    sys.path.insert(0, repo)
    os.chdir(repo)
    os.makedirs(known.run_dir, exist_ok=True)

    import torch
    from ema_pytorch import EMA
    import tqdm

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(float(known.mem_fraction), 0)

    # Official code beyond this point (imported, not copied).
    from common.train_utils import save_checkpoint, save_ema
    from common.utils import str2bool  # noqa: F401  (imported for parser side effects)
    from maze.data import IGNORE_INDEX, build_dataloaders
    from maze.train import build_parser, compute_acc_ddp, forward_with_energy
    from maze.wnet import MazeWinfreeNet

    parser = build_parser()
    args = parser.parse_args(rest)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(enabled=True)

    t0 = time.time()

    # ---- resume detection (before seeding/model init so RNG states can be restored) ----
    state_path = os.path.join(known.run_dir, "wrapper_state.pth")
    ckpt_path = os.path.join(known.run_dir, "checkpoint_latest.pth")
    if not os.path.exists(ckpt_path):
        ckpt_path = newest_glob(known.run_dir, "checkpoint_*.pth")
    ema_path = os.path.join(known.run_dir, "ema_latest.pth")
    if not os.path.exists(ema_path) and ckpt_path:
        ema_path = ckpt_path.replace("checkpoint_", "ema_", 1)
    resumed = False
    wrapper_state = None
    if ckpt_path is not None and os.path.exists(state_path):
        wrapper_state = torch.load(state_path, map_location="cpu", weights_only=False)
        resumed = True
        print(f"Resume: newest checkpoint pair {os.path.basename(ckpt_path)} / "
              f"{os.path.basename(ema_path) if ema_path else '<none>'}", flush=True)
    elif ckpt_path is not None:
        print(f"WARNING: found {ckpt_path} but no wrapper_state.pth; starting FRESH. "
              "Move the old run dir aside to resume it.", flush=True)

    # ---- official ordering: seed -> dataloaders -> model/optimizer/scheduler/EMA ----
    if not resumed and args.seed is not None:
        seed = args.seed
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)

    trainloader, testloader, _, _ = build_dataloaders(
        data_root=args.data_root,
        batch_size=args.batchsize,
        test_batch_size=100,
        num_workers=args.num_workers,
        is_ddp=False,
        rank=0,
        world_size=1,
        worker_init_fn=None,
        pin_memory=True,
        prefetch_factor=4,
    )
    print(f"Train size: {len(trainloader.dataset)} | Test size: {len(testloader.dataset)}", flush=True)

    base_net = MazeWinfreeNet(
        ch=args.ch,
        L=args.L,
        T=args.T,
        coupling=args.coupling,
        gamma=args.gamma,
        group_size=args.group_size,
        norm=args.norm,
        heads=args.heads,
        output_ksize=args.output_ksize,
    ).to(device)
    total_params = sum(p.numel() for p in base_net.parameters() if p.requires_grad)
    print(f"Total number of parameters: {total_params}", flush=True)

    n_ckpt = enable_winfree_step_checkpointing(base_net, torch)
    print(f"Gradient checkpointing enabled on {n_ckpt} Winfree layer(s) "
          "(winfree_step, use_reentrant=False, preserve_rng_state=True)", flush=True)

    optimizer = torch.optim.Adam(base_net.parameters(), lr=args.lr)
    scheduler1 = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=8800)
    scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200, eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[scheduler1, scheduler2], milestones=[8800]
    )
    ema = EMA(
        base_net,
        beta=args.beta,
        update_every=args.ema_update_every,
        update_after_step=args.ema_update_after_step,
    )

    epochs_done = 0
    wall_prev_total = 0.0
    if resumed:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        base_net.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ema_path and os.path.exists(ema_path):
            ema.load_state_dict(torch.load(ema_path, map_location="cpu", weights_only=False)["model_state_dict"])
        scheduler.load_state_dict(wrapper_state["scheduler_state"])
        epochs_done = int(wrapper_state["epochs_done"])
        wall_prev_total = float(wrapper_state.get("wall_seconds_total", 0.0))
        if int(ckpt["epoch"]) + 1 != epochs_done:
            raise RuntimeError(
                f"checkpoint epoch {ckpt['epoch']}+1 != wrapper_state epochs_done {epochs_done}")
        rng = wrapper_state.get("rng", {})
        if "torch" in rng:
            torch.set_rng_state(rng["torch"])
        if "numpy" in rng:
            np.random.set_state(rng["numpy"])
        if "random" in rng:
            random.setstate(rng["random"])
        if "cuda" in rng and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        print(f"Resumed at epoch {epochs_done} | EMA initted={bool(ema.initted)} step={int(ema.step)} "
              f"| lr={optimizer.param_groups[0]['lr']:.3e}", flush=True)

    class_weights = torch.tensor(
        [args.w_wall, args.w_free, args.w_start, args.w_goal, args.w_path],
        dtype=torch.float32,
        device=device,
    )
    criterion = torch.nn.CrossEntropyLoss(
        weight=class_weights, ignore_index=IGNORE_INDEX, reduction="none"
    )

    use_amp = bool(args.amp and torch.cuda.is_available())
    use_fp16_scaler = bool(use_amp and args.amp_dtype == "fp16")
    use_bf16 = bool(use_amp and args.amp_dtype == "bf16")
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16_scaler)

    budget_s = None if known.wall_budget_minutes is None else float(known.wall_budget_minutes) * 60.0
    margin_s = float(known.wall_margin_minutes) * 60.0

    accounting = {"wall_written": 0.0, "resume_written": False}

    def save_all(epoch_idx, total_loss):
        save_checkpoint(base_net, optimizer, epoch_idx, total_loss,
                        checkpoint_dir=known.run_dir, latest=True)
        save_ema(ema, epoch_idx, checkpoint_dir=known.run_dir, latest=True)
        rng = {"torch": torch.get_rng_state()}
        try:
            rng["numpy"] = np.random.get_state()
            rng["random"] = random.getstate()
        except Exception:
            pass
        if torch.cuda.is_available():
            try:
                rng["cuda"] = torch.cuda.get_rng_state_all()
            except Exception:
                pass
        torch.save(
            {
                "epochs_done": epoch_idx + 1,
                "scheduler_state": scheduler.state_dict(),
                "rng": rng,
                "wall_seconds_total": wall_prev_total + (time.time() - t0),
                "update_utc": now_utc(),
            },
            state_path,
        )
        with open(os.path.join(known.run_dir, "epochs_done.txt"), "w", encoding="utf-8") as fh:
            fh.write(str(epoch_idx + 1))
        peak = None
        if torch.cuda.is_available():
            peak = torch.cuda.max_memory_allocated() / 2**30
        update_run_record(known.run_record, time.time() - t0, epoch_idx + 1, resumed, peak,
                          accounting=accounting)

    stop_reason = "completed all epochs"
    last_epoch = epochs_done - 1  # index of the last fully trained epoch
    total_loss = 0.0
    for epoch in range(epochs_done, args.epochs):
        if budget_s is not None:
            elapsed = time.time() - t0
            if elapsed > budget_s - margin_s:
                stop_reason = f"wall budget: elapsed {elapsed/60:.1f} min > budget-margin"
                break

        total_loss = 0.0
        total_energy = 0.0

        base_net.train()
        ema.train()

        pbar = tqdm.tqdm(trainloader, disable=False)
        for X, Y in pbar:
            X = X.to(device, non_blocking=True)
            Y = Y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # official loss exactly (maze/train.py:350-357): masked mean over the
            # valid cells of THIS batch, one forward over the whole batch.
            if use_fp16_scaler:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits, energy = forward_with_energy(base_net, X)
                    loss_map = criterion(logits.permute(0, 3, 1, 2), Y)
                    valid = (Y != IGNORE_INDEX).float()
                    loss = (loss_map * valid).sum() / valid.sum().clamp_min(1.0)
                scaler.scale(loss).backward()
            elif use_bf16:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits, energy = forward_with_energy(base_net, X)
                    loss_map = criterion(logits.permute(0, 3, 1, 2), Y)
                    valid = (Y != IGNORE_INDEX).float()
                    loss = (loss_map * valid).sum() / valid.sum().clamp_min(1.0)
                loss.backward()
            else:
                logits, energy = forward_with_energy(base_net, X)
                loss_map = criterion(logits.permute(0, 3, 1, 2), Y)
                valid = (Y != IGNORE_INDEX).float()
                loss = (loss_map * valid).sum() / valid.sum().clamp_min(1.0)
                loss.backward()

            if use_fp16_scaler:
                scaler.unscale_(optimizer)
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(base_net.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                if args.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(base_net.parameters(), args.grad_clip)
                optimizer.step()

            ema.update()

            total_loss += float(loss.item())
            total_energy += float(energy.item())

        total_loss /= max(len(trainloader), 1)
        total_energy /= max(len(trainloader), 1)

        print(
            f"Epoch [{epoch + 1}/{args.epochs}], Loss: {total_loss:.6f}, FinalEnergy: {total_energy:.6f}",
            flush=True,
        )

        if (epoch + 1) % args.eval_freq == 0:
            metrics = compute_acc_ddp(base_net, testloader, device)
            ema_metrics = compute_acc_ddp(ema.ema_model, testloader, device)
            print("[Test]", {k: round(v, 6) for k, v in metrics.items()}, flush=True)
            print("[EMA Test]", {k: round(v, 6) for k, v in ema_metrics.items()}, flush=True)

        scheduler.step()

        if (epoch + 1) % args.checkpoint_every == 0:
            save_all(epoch, total_loss)

        last_epoch = epoch

    # ---- final save (official end-of-run names) + last checkpoint pair ----
    if last_epoch >= epochs_done:
        save_all(last_epoch, total_loss)
    torch.save(base_net.state_dict(), os.path.join(known.run_dir, "model.pth"))
    torch.save(ema.state_dict(), os.path.join(known.run_dir, "ema_model.pth"))
    print(f"Stopped: {stop_reason} | epochs_done={last_epoch + 1}", flush=True)
    print(f"Saved final model.pth and ema_model.pth to {known.run_dir}", flush=True)
    if torch.cuda.is_available():
        print(f"Peak GPU allocated: {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
    update_run_record(known.run_record, time.time() - t0, last_epoch + 1, resumed,
                      accounting=accounting)


if __name__ == "__main__":
    main()
