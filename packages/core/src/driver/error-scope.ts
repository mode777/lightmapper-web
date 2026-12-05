/**
 * Validation-error capture for GPU stages.
 *
 * WebGPU validation errors never throw — an invalid pipeline, bind group
 * or draw becomes a silent no-op that merely reports to the console, so a
 * broken stage "succeeds" with empty textures (docs/PORTING_PLAYBOOK.md
 * §5.10). Every stage therefore runs inside a validation error scope and
 * rejects on the first GPU error.
 *
 * Not a port: this is WebGPU-specific error handling. The scope discipline
 * it implements is part of the bake contract (ARCHITECTURE §6): whatever
 * happens, the device's error-scope stack is left exactly as it was found —
 * also on a caller-owned device, where nothing else would clean up after a
 * failed bake.
 */

/** A GPU validation error raised inside a stage. */
export class GpuValidationError extends Error {
  constructor(readonly stage: string, message: string) {
    super(`${stage} GPU validation error: ${message}`);
    this.name = 'GpuValidationError';
  }
}

/**
 * Run `body` inside a validation error scope.
 *
 * - Resolves with the body's result when no GPU error was reported.
 * - Rejects with a `GpuValidationError` naming `stage` otherwise.
 * - Rethrows the body's own error unchanged (cancellation, a lost device,
 *   a failed precondition) — after balancing the scope stack.
 *
 * The pop is tracked so the stack is popped exactly once per push: when the
 * pop itself reports the validation error, the failure path must not pop a
 * second time (that would consume a scope the *caller* had pushed).
 */
export async function withGpuValidation<T>(
  device: GPUDevice,
  stage: string,
  body: () => Promise<T>,
): Promise<T> {
  device.pushErrorScope('validation');
  let scopeOpen = true;
  try {
    const result = await body();
    const error = await device.popErrorScope();
    scopeOpen = false;
    if (error !== null) {
      throw new GpuValidationError(stage, error.message);
    }
    return result;
  } catch (error) {
    if (scopeOpen) {
      // The pop above never ran. An unmatched push would corrupt the
      // device's error-scope stack (popping an empty stack just rejects,
      // which is fine here).
      await device.popErrorScope().catch(() => undefined);
    }
    throw error;
  }
}
