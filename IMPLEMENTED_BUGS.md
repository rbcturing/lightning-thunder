# Already-Implemented Bugs (Do Not Repeat)

This list tracks bugs that have already been used in previous branches or instance reviews. When adding new planted bugs, ensure they are **not** in this list.

1. **SAME_INPUT cache index** — In the SAME_INPUT cache branch in thunder/__init__.py cache_entry is taken from cs.interpreter_cache[-1] instead of cs.interpreter_cache[0], so the wrong (last) cached entry is reused instead of the first.

2. **Value-based loop condition** — In get_computation_and_inputs in thunder/__init__.py the value-based cache-matching loop is entered only when cache_option is SAME_INPUT (try_value_cache = cd.cache_option is CACHE_OPTIONS.SAME_INPUT) instead of when CONSTANT_VALUES or SYMBOLIC_VALUES, so cache matching never runs for value-based modes.

3. **Wrong prologue after cache miss** — In get_computation_and_inputs in thunder/__init__.py after a cache miss the prologue is invoked from cs.interpreter_cache[0] when the cache is non-empty (prologue_entry = cs.interpreter_cache[0] if cs.interpreter_cache else cache_entry) instead of from the newly built cache_entry, so the wrong prologue runs.

4. **SAME_INPUT cache stats** — In the SAME_INPUT cache hit branch in thunder/__init__.py cache hits are recorded as cache misses (cs.cache_misses += 1 instead of cs.cache_hits += 1), so cache statistics are wrong and hit rate is misreported.

5. **flat_args/flat_output swapped** — In maybe_connect_to_autograd in thunder/__init__.py flat_args and flat_output are swapped when passed to connect_to_autograd, so autograd receives the wrong flat args and outputs and backward can be incorrect.

6. **get_cache_option default** — In get_cache_option in thunder/core/compile_data.py when cd is None the function returns CACHE_OPTIONS.NO_CACHING instead of CACHE_OPTIONS.CONSTANT_VALUES, so code outside the compile context gets the wrong default cache option.

7. **skip_check_on_input_tensors inverted** — In _with_prologue_pruning_transform in thunder/dynamo/compiler.py skip_check_on_input_tensors is passed as not is_torch_compile_without_dynamic instead of the flag itself, inverting the intended behavior and breaking prologue pruning.

8. **trace_from_bsym_or_bsyms wrong index** — In trace_from_bsym_or_bsyms in thunder/transforms/constant_folding.py trace_args and trace_name are taken from bsyms[-1] instead of bsyms[0], so when there are multiple bound symbols the wrong one is used for the trace.

9. **populate_cache_info autocast inverted** — In populate_cache_info in thunder/__init__.py cache_info["is_autocast_enabled"] is set to not is_autocast_enabled, inverting the stored autocast state and breaking downstream cache or behavior that relies on it.

10. **return_none_instead_of_grads inverted** — In apply_transforms_and_build_cache_entry in thunder/__init__.py return_none_instead_of_grads is set to not (is_fsdp_enabled and cache_info["no_grad_sync"]), inverting the intended FSDP no_sync grad return behavior for newly built cache entries.

11. **is_dynamic_inputs last input ignored** — In ThunderCompiler.__call__ in thunder/dynamo/compiler.py is_dynamic_inputs is called with sample_args[:-1] so the last input is ignored when deciding dynamic vs static, breaking guards when only the last input has dynamic shape.

12. **SAME_INPUT placeholder without prologue** — In the SAME_INPUT cache branch in thunder/__init__.py the code returns cache_entry and placeholder inps/pro_to_epi ((), ()) without calling the prologue pro(*args, **kwargs), so reused cache entries are executed with wrong or uninitialized inputs.

13. **split_into_forward_and_backward pop()** — In split_into_forward_and_backward in thunder/transforms/autodiff.py output_pos[bsym.args[0].name].pop() is used instead of .pop(0), so when the same output name appears multiple times in fw_output the grad is assigned to the wrong index when iterating in reverse.

14. **cache_get vs cache_put key order** — In thunder/common.py cache_get passes (distributed_key, autocast_key) to _make_cache_key while cache_put passes (autocast_key, distributed_key), so key order differs and cache lookup fails when both are present.

15. **_can_be_reshaped <= instead of ==** — In _can_be_reshaped in thunder/core/update_aliases.py the comparison uses <= instead of == so larger numel is allowed and wrong alias/reshape mapping can be produced.

16. **_inplace_copy_sanity_check >= instead of >** — In _inplace_copy_sanity_check in thunder/core/transform_common.py the check uses last_used_idx >= idx instead of > idx so a consumer at the same index as copy_ incorrectly raises or allows false positives.
