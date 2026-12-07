from __future__ import annotations

from dataclasses import dataclass
from typing import List

from aci.models import RuntimeProfile


@dataclass
class BuiltCommand:
    args: List[str]
    powershell: str
    profile_id: str


def build_llama_command(profile: RuntimeProfile) -> BuiltCommand:
    if not profile.llama_server:
        raise ValueError("llama_server path is not configured")
    if not profile.model_path:
        raise ValueError("model_path is empty")

    args: List[str] = [
        profile.llama_server,
        "-m", profile.model_path,
        "--host", profile.host,
        "--port", str(profile.port),
        "-c", str(profile.ctx),
    ]

    if profile.threads is not None:
        args.extend(["-t", str(profile.threads)])

    args.extend(["-ngl", str(profile.ngl)])

    if profile.split_mode:
        args.extend(["--split-mode", profile.split_mode])
    if profile.main_gpu is not None:
        args.extend(["--main-gpu", str(profile.main_gpu)])
    if profile.tensor_split:
        args.extend(["--tensor-split", profile.tensor_split])

    if profile.parallel is not None:
        parallel_flag = profile.parallel_flag or "--parallel"
        args.extend([parallel_flag, str(profile.parallel)])

    if profile.batch is not None:
        args.extend(["-b", str(profile.batch)])
    if profile.ubatch is not None:
        args.extend(["-ub", str(profile.ubatch)])

    if profile.flash_attn is True:
        args.append("--flash-attn")
    elif isinstance(profile.flash_attn, str) and profile.flash_attn:
        args.extend(["--flash-attn", profile.flash_attn])
    if profile.jinja:
        args.append("--jinja")
    if profile.extra_args:
        args.extend(profile.extra_args)

    return BuiltCommand(args=args, powershell=_to_powershell(profile, args), profile_id=profile.id)


def _quote_ps(value: str) -> str:
    """Quote for PowerShell single-quoted literals.

    The real process is started via subprocess argument list, so this is for
    display/copy only. Single quotes avoid interpolation of $, backticks and
    most PowerShell metacharacters; embedded single quotes are doubled.
    """
    escaped = str(value).replace("'", "''")
    return f"'{escaped}'"


def _to_powershell(profile: RuntimeProfile, args: List[str]) -> str:
    lines = []
    if profile.cuda_visible_devices:
        lines.append(f'$env:CUDA_VISIBLE_DEVICES={_quote_ps(profile.cuda_visible_devices)}')
        lines.append("")
    lines.append(f'$LLAMA={_quote_ps(profile.llama_server)}')
    lines.append(f'$MODEL={_quote_ps(profile.model_path)}')
    lines.append("")
    lines.append("& $LLAMA `")

    # Skip executable path because it is represented by $LLAMA.
    i = 1
    chunks = []
    while i < len(args):
        token = args[i]
        if token == "-m":
            chunks.append('  -m "$MODEL"')
            i += 2
            continue
        # flags without value. Some llama.cpp flags can be either boolean
        # or value-based depending on version/profile, e.g. --flash-attn vs
        # --flash-attn auto. Treat --flash-attn as boolean only when the next
        # token is missing or clearly another flag.
        if token in {"--jinja"}:
            chunks.append(f"  {token}")
            i += 1
            continue
        if token == "--flash-attn" and (i + 1 >= len(args) or args[i + 1].startswith("-")):
            chunks.append("  --flash-attn")
            i += 1
            continue
        if i + 1 < len(args):
            value = args[i + 1]
            if _needs_ps_quote(value):
                value = _quote_ps(value)
            chunks.append(f"  {token} {value}")
            i += 2
        else:
            chunks.append(f"  {token}")
            i += 1

    lines.extend([chunk + (" `" if idx < len(chunks) - 1 else "") for idx, chunk in enumerate(chunks)])
    return "\n".join(lines)


def _needs_ps_quote(value: str) -> bool:
    if value == "":
        return True
    special = set(" ;&|<>$`'\\:\t\r\n")
    return any(ch in special for ch in str(value))
