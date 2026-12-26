"""Local Bazel bool build setting for optional RattleCV nonfree targets (no external deps)."""

NonFreeFlagInfo = provider(
    doc = "Carries the boolean value of //nonfree:enable_nonfree.",
    fields = ["value"],
)


def _bool_flag_impl(ctx):
    return NonFreeFlagInfo(value = ctx.build_setting_value)


bool_flag = rule(
    implementation = _bool_flag_impl,
    build_setting = config.bool(flag = True),
)
