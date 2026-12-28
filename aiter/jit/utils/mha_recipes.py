# ck-tile fmha generate.py target for each gfx9 build arch that has a
# validated CK FMHA kernel set. Keep this list explicit: an arch that is not
# in the list keeps the generate.py default.
_CK_FMHA_GFX9_TARGETS = {
    "gfx942": "gfx942",
    "gfx950": "gfx950",
}


def ck_mha_fwd_prebuild(
    mode: int, archs: list[str], *, force: bool = False
) -> tuple[tuple[str, ...], list[str]]:
    """Return generic modules to exclude and extra varlen variants to build.

    Mode 1 already excludes generic CK MHA. Mode 2 includes all forward
    modules. Keep the existing recipes for any target without FlyDSL FMHA.
    """
    if not force and archs and set(archs) <= {"gfx942", "gfx950"}:
        if mode == 2:
            return (
                "module_mha_fwd",
                "module_mha_varlen_fwd",
                "module_mha_batch_prefill",
                "libmha_fwd",
            ), []
        return (), []

    if mode != 1:
        return (), []
    names = [
        "mha_varlen_fwd_bf16_nlogits_nbias_mask_nlse_ndropout_nskip_nqscale",
        "mha_varlen_fwd_bf16_nlogits_nbias_nmask_lse_ndropout_nskip_nqscale",
        "mha_varlen_fwd_bf16_nlogits_nbias_mask_lse_ndropout_nskip_nqscale",
        "mha_varlen_fwd_bf16_nlogits_nbias_nmask_nlse_ndropout_nskip_nqscale",
    ]
    if "gfx942" in archs:
        names += [name + "_fixed_d128" for name in names]
    return (), names


def _ck_targets_flag() -> str:
    """Return the ``--targets`` option for ck-tile's fmha ``generate.py``.

    ck-tile's ``generate.py`` defaults to ``--targets gfx9,gfx950``. For a
    non-gfx9 arch (gfx10/11/12), this default gives an empty kernel set, and
    ``mha_fwd`` fails at dispatch with "invalid argument for fmha_fwd". Thus,
    when ``get_gfx()`` gives a non-gfx9 arch, return that arch. ``get_gfx()``
    gives the build arch, not the arch of the live GPU: the last arch in
    GPU_ARCHS, or the detected arch for "native".

    For a gfx9 arch, the default also generates the instances of the gfx9
    target that is not built. hipcc compiles only for the build archs
    (GPU_ARCHS, or the detected arch for "native"), so these instances cannot
    run, but they add build time. When all build archs are in
    ``_CK_FMHA_GFX9_TARGETS``, return only their targets. For other build
    archs, and when the arch detection fails, return "" to keep the default.
    """
    try:
        if __package__:
            from .chip_info import get_gfx, get_gfx_list
        else:  # Standalone build scripts load these modules directly.
            from chip_info import get_gfx, get_gfx_list

        gfx = get_gfx()
        build_archs = get_gfx_list()
    except Exception:  # noqa: BLE001
        return ""
    if not gfx.startswith("gfx9"):
        return f" --targets {gfx}"
    targets = [_CK_FMHA_GFX9_TARGETS.get(arch) for arch in build_archs]
    if not targets or None in targets:
        return ""
    return " --targets " + ",".join(dict.fromkeys(targets))


def compose_mha_fwd_variant_suffix_and_filter(
    dtype: str,
    logits_positive: bool,
    has_bias: bool,
    has_alibi: bool,
    use_mask: bool,
    return_lse: bool,
    dropout_zero: bool,
    skip_zero: bool,
    has_qscale: bool,
    *,
    fixed_d128: bool = False,
) -> tuple[str, str]:
    dtype_token = f"_{dtype}"
    logits_token = "_logits" if logits_positive else "_nlogits"
    if has_bias:
        bias_token = "_bias"
    elif has_alibi:
        bias_token = "_alibi"
    else:
        bias_token = "_nbias"
    mask_token = "_mask" if use_mask else "_nmask"
    lse_token = "_lse" if return_lse else "_nlse"
    dropout_token = "_ndropout" if dropout_zero else "_dropout"
    skip_token = "_nskip" if skip_zero else "_skip"
    qscale_token = "_nqscale" if has_qscale else "_pertensor"

    suffix = (
        dtype_token
        + logits_token
        + bias_token
        + mask_token
        + lse_token
        + dropout_token
        + skip_token
        + qscale_token
    )

    prefix = f"*{dtype}*"
    if fixed_d128:
        # Exclude the 64-row specialization selected by batch-dependent occupancy.
        suffix += "_fixed_d128"
        prefix = f"fmha_fwd_d128_{dtype}_group_b128x128*"
    filt = (
        prefix
        + ("_logits*" if logits_positive else "_nlogits*")
        + ("_bias*" if has_bias else ("_alibi*" if has_alibi else "_nbias*"))
        + ("_mask*" if use_mask else "_nmask*")
        + ("_lse*" if return_lse else "_nlse*")
        + ("_ndropout*" if dropout_zero else "_dropout*")
        + ("_nskip*" if skip_zero else "_skip*")
        + ("_nqscale*" if has_qscale else "_pertensor*")
    )
    return suffix, filt


def _parse_mha_varlen_fwd_md_name(md_name: str):
    dtype = (
        "bf16" if "_bf16" in md_name else ("fp16" if "_fp16" in md_name else "fp8bf16")
    )
    logits_positive = "_logits" in md_name and "_nlogits" not in md_name
    has_bias = "_bias" in md_name
    has_alibi = "_alibi" in md_name
    use_mask = "_mask" in md_name and "_nmask" not in md_name
    return_lse = "_lse" in md_name and "_nlse" not in md_name
    dropout_zero = "_ndropout" in md_name
    skip_zero = "_nskip" in md_name
    has_qscale = "_nqscale" in md_name
    return (
        dtype,
        logits_positive,
        has_bias,
        has_alibi,
        use_mask,
        return_lse,
        dropout_zero,
        skip_zero,
        has_qscale,
    )


def get_mha_varlen_prebuild_variants_by_names(
    md_names: list[str], ck_dir: str, receipt: int = 200
) -> list[dict]:
    variants: list[dict] = []
    for md_name in md_names:
        (
            dtype,
            logits_positive,
            has_bias,
            has_alibi,
            use_mask,
            return_lse,
            dropout_zero,
            skip_zero,
            has_qscale,
        ) = _parse_mha_varlen_fwd_md_name(md_name)
        suffix, filter_pattern = compose_mha_fwd_variant_suffix_and_filter(
            dtype=dtype,
            logits_positive=logits_positive,
            has_bias=has_bias,
            has_alibi=has_alibi,
            use_mask=use_mask,
            return_lse=return_lse,
            dropout_zero=dropout_zero,
            skip_zero=skip_zero,
            has_qscale=has_qscale,
            fixed_d128=md_name.endswith("_fixed_d128"),
        )
        blob_gen_cmd = [
            f"{ck_dir}/example/ck_tile/01_fmha/generate.py -d fwd --receipt {receipt} --filter {filter_pattern} --output_dir {{}}{_ck_targets_flag()}",
            f'{ck_dir}/example/ck_tile/01_fmha/generate.py -d fwd_splitkv --receipt {receipt} --filter " @ " --output_dir {{}}{_ck_targets_flag()}',
        ]
        variants.append(
            {"md_name": f"mha_varlen_fwd{suffix}", "blob_gen_cmd": blob_gen_cmd}
        )
    return variants
