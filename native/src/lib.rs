#![deny(unsafe_op_in_unsafe_fn)]

use std::mem::{align_of, size_of, MaybeUninit};
use std::ops::Range;
use std::os::raw::c_int;
use std::slice;

const CHANNELS: usize = 3;
const SUCCESS: c_int = 0;
const INVALID_ARGUMENT: c_int = 1;

fn posterize_rgb(gray: &[f32], threshold: f32, rgb: &mut [MaybeUninit<f32>]) -> bool {
    if gray.len().checked_mul(CHANNELS) != Some(rgb.len()) {
        return false;
    }

    for (&value, pixel) in gray.iter().zip(rgb.chunks_exact_mut(CHANNELS)) {
        let component = if value > threshold { 1.0 } else { 0.0 };
        pixel.fill(MaybeUninit::new(component));
    }
    true
}

fn buffer_range(pointer: *const f32, len: usize) -> Option<Range<usize>> {
    let start = pointer as usize;
    let bytes = len.checked_mul(size_of::<f32>())?;
    if pointer.is_null() || start & (align_of::<f32>() - 1) != 0 || bytes > isize::MAX as usize {
        return None;
    }
    Some(start..start.checked_add(bytes)?)
}

/// Apply a strict comparison and write three equal output channels per input.
/// An empty input succeeds without touching either pointer.
///
/// # Safety
/// For nonempty, otherwise valid arguments, `gray` must point to `pixels`
/// initialized floats in one allocation, and `rgb` must point to writable
/// storage for `3 * pixels` floats in one allocation. The buffers must remain
/// valid throughout the call. Other threads must not mutate the input or access
/// the output during the call. Overlapping ranges are rejected before use.
#[no_mangle]
pub unsafe extern "C" fn posterize_rgb_v1(
    gray: *const f32,
    pixels: usize,
    threshold: f32,
    rgb: *mut f32,
) -> c_int {
    if pixels == 0 {
        return SUCCESS;
    }

    let Some(components) = pixels.checked_mul(CHANNELS) else {
        return INVALID_ARGUMENT;
    };
    let Some(input) = buffer_range(gray, pixels) else {
        return INVALID_ARGUMENT;
    };
    let Some(output) = buffer_range(rgb, components) else {
        return INVALID_ARGUMENT;
    };
    if input.start < output.end && output.start < input.end {
        return INVALID_ARGUMENT;
    }

    // SAFETY: the caller provides allocated buffers of these lengths. Alignment,
    // null pointers, range overflow and overlap were checked before making slices.
    let (gray, rgb) = unsafe {
        (
            slice::from_raw_parts(gray, pixels),
            slice::from_raw_parts_mut(rgb.cast::<MaybeUninit<f32>>(), components),
        )
    };
    if posterize_rgb(gray, threshold, rgb) {
        SUCCESS
    } else {
        INVALID_ARGUMENT
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    fn render(gray: &[f32; 3], threshold: f32) -> [f32; 9] {
        let mut rgb = MaybeUninit::<[f32; 9]>::uninit();
        // SAFETY: the exact-sized caller output may initially be uninitialized.
        let status = unsafe {
            posterize_rgb_v1(
                gray.as_ptr(),
                gray.len(),
                threshold,
                rgb.as_mut_ptr().cast(),
            )
        };
        assert_eq!(status, SUCCESS);
        // SAFETY: on success the native function initializes all nine components.
        unsafe { rgb.assume_init() }
    }

    #[test]
    fn uses_strict_threshold_and_repeats_rgb() {
        let threshold = 0.5f32;
        let lower = f32::from_bits(threshold.to_bits() - 1);
        let upper = f32::from_bits(threshold.to_bits() + 1);
        let rgb = render(&[lower, threshold, upper], threshold);
        assert_eq!(rgb, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn follows_ieee_comparisons() {
        let rgb = render(&[f32::NAN, f32::NEG_INFINITY, f32::INFINITY], 0.0);
        assert_eq!(rgb, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        assert_eq!(render(&[0.0, 0.0, 1.0], f32::NAN), [0.0; 9]);
    }

    #[test]
    fn rejects_incorrect_output_length_without_writing() {
        let mut rgb = [MaybeUninit::new(99.0); 2];
        assert!(!posterize_rgb(&[1.0], 0.0, &mut rgb));
        // SAFETY: the caller preinitialized both elements and rejection leaves them alone.
        assert_eq!(
            rgb.map(|component| unsafe { component.assume_init() }),
            [99.0; 2]
        );
    }

    #[test]
    fn ffi_accepts_empty_input_without_pointers() {
        // SAFETY: zero pixels require no input or output storage.
        let status = unsafe { posterize_rgb_v1(ptr::null(), 0, 0.0, ptr::null_mut()) };
        assert_eq!(status, SUCCESS);
    }

    #[test]
    fn ffi_rejects_invalid_ranges_without_dereferencing() {
        let mut floats = [0.0; 6];
        let overlap = floats.as_mut_ptr();
        // SAFETY: each case is rejected by argument checking before dereferencing.
        unsafe {
            assert_eq!(
                posterize_rgb_v1(ptr::null(), 1, 0.0, overlap),
                INVALID_ARGUMENT,
            );
            assert_eq!(
                posterize_rgb_v1(overlap, 1, 0.0, ptr::null_mut()),
                INVALID_ARGUMENT,
            );
            assert_eq!(
                posterize_rgb_v1(overlap, usize::MAX, 0.0, overlap),
                INVALID_ARGUMENT,
            );
            assert_eq!(posterize_rgb_v1(overlap, 1, 0.0, overlap), INVALID_ARGUMENT);
            assert_eq!(
                posterize_rgb_v1(overlap.cast::<u8>().add(1).cast(), 1, 0.0, overlap),
                INVALID_ARGUMENT,
            );
        }
    }

    #[test]
    fn ffi_writes_to_caller_buffer() {
        let gray = [0.2, 0.8];
        let mut rgb = [99.0; 6];
        // SAFETY: arrays are distinct and have the requested lengths.
        let result = unsafe { posterize_rgb_v1(gray.as_ptr(), gray.len(), 0.5, rgb.as_mut_ptr()) };
        assert_eq!(result, SUCCESS);
        assert_eq!(rgb, [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    }
}
