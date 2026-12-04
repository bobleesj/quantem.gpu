#include <metal_stdlib>
using namespace metal;

// Bounded single-block bitshuffle+LZ4 uint16 decoder used by Python MPS
// (`quantem.gpu.io.hdf5.mps.decode`). Decodes one 8192-byte bitshuffle block
// into threadgroup memory and unshuffles it directly into the uint16 output
// without a device-memory scratch round trip.

constant uint kLZ4Threads = 32;
constant uint kBslz4BlockBytes = 8192;

inline void bslz4Barrier() {
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

inline ushort bslz4ReadWordDevice(const device uchar *address) {
    return ushort(address[0]) | (ushort(address[1]) << 8);
}

struct BSLZ4Token {
    uint literals;
    uint matches;
};

inline BSLZ4Token bslz4DecodeToken(uchar value) {
    return BSLZ4Token{uint((value & 0xf0) >> 4), uint(value & 0x0f)};
}

inline void bslz4CopyDeviceToThreadgroup(
    threadgroup uchar *destination,
    const device uchar *source,
    uint length,
    uint threadIndex
) {
    for (uint index = threadIndex; index < length; index += kLZ4Threads) {
        destination[index] = source[index];
    }
}

inline void bslz4CopyRepeatDeviceToThreadgroup(
    threadgroup uchar *destination,
    const device uchar *source,
    uint distance,
    uint length,
    uint threadIndex
) {
    uint repeatMask = distance - 1u;
    if (distance == 2u) {
        // A 32-lane stride preserves lane parity, so every write by this lane
        // uses the same one of the two stable history bytes. Load it once.
        uchar repeated = source[threadIndex & 1u];
        for (uint index = threadIndex; index < length; index += kLZ4Threads) {
            destination[index] = repeated;
        }
    } else if (distance != 0u && (distance & repeatMask) == 0u) {
        for (uint index = threadIndex; index < length; index += kLZ4Threads) {
            destination[index] = source[index & repeatMask];
        }
    } else {
        for (uint index = threadIndex; index < length; index += kLZ4Threads) {
            destination[index] = source[index % distance];
        }
    }
}

inline void bslz4CopyThreadgroupToThreadgroup(
    threadgroup uchar *destination,
    threadgroup const uchar *source,
    uint length,
    uint threadIndex
) {
    for (uint index = threadIndex; index < length; index += kLZ4Threads) {
        destination[index] = source[index];
    }
}

inline void bslz4CopyRepeatThreadgroupToThreadgroup(
    threadgroup uchar *destination,
    threadgroup const uchar *source,
    uint distance,
    uint length,
    uint threadIndex
) {
    // Every lane reads only the already-produced history window. Keep this
    // byte-addressed: packed threadgroup stores were not reliably aligned on
    // all Apple GPU generations and corrupted rare legal LZ4 repeats.
    uint repeatMask = distance - 1u;
    if (distance == 2u) {
        // A 32-lane stride preserves lane parity, so every write by this lane
        // uses the same one of the two stable history bytes. Load it once.
        if (threadIndex < length) {
            uchar repeated = source[threadIndex & 1u];
            for (uint index = threadIndex; index < length; index += kLZ4Threads) {
                destination[index] = repeated;
            }
        }
    } else if (distance != 0u && (distance & repeatMask) == 0u) {
        for (uint index = threadIndex; index < length; index += kLZ4Threads) {
            destination[index] = source[index & repeatMask];
        }
    } else {
        for (uint index = threadIndex; index < length; index += kLZ4Threads) {
            destination[index] = source[index % distance];
        }
    }
}

inline void bslz4CopyOverlapThreadgroupToThreadgroup(
    threadgroup uchar *destination,
    threadgroup const uchar *source,
    uint distance,
    uint length,
    uint threadIndex
) {
    if (distance < length) {
        bslz4CopyRepeatThreadgroupToThreadgroup(
            destination, source, distance, length, threadIndex
        );
    } else {
        bslz4CopyThreadgroupToThreadgroup(
            destination, source, length, threadIndex
        );
    }
}

// The direct-input decoder for bytes that come straight from a file. It
// returns false for a stream that does not decode to exactly one 8192-byte
// block (a truncated or corrupt chunk, for example of a file still being
// written), and no read or write leaves its buffer: literals, match offsets
// and length extensions lie inside the compressed stream, a match copies from
// bytes this block already wrote (0 < offset <= decoded), and every write
// stays inside the block.
//
// A refused sequence is clamped to the room it has, so it copies only bytes
// that are safe to copy, and decoding runs on to the end of the stream: the
// loop has no early exit. All lanes of the SIMD group see the same token
// values, so they clamp together.
inline bool bslz4DecompressStreamDirectBoundedToThreadgroup(
    threadgroup uchar *decompressed,
    const device uchar *compressed,
    uint compressedLength,
    uint threadIndex
) {
    uint outputIndex = 0;
    uint inputIndex = 0;
    // A valid stream is at most its block, one length byte per 255 literals
    // and 3 bytes long, so a stream of more than two blocks is refused unread:
    // the time to decode a block stays bounded by the block, whatever its
    // length field claims, and no summed length can wrap 32 bits.
    bool valid = compressedLength <= 2u * kBslz4BlockBytes;
    compressedLength = valid ? compressedLength : 0u;
    while (inputIndex < compressedLength) {
        BSLZ4Token token = bslz4DecodeToken(compressed[inputIndex++]);
        uint literalCount = token.literals;
        if (token.literals == 15) {
            // A length that runs off the stream leaves no byte to copy, so its
            // 15 or more literals are refused below.
            uchar next = 0xff;
            while (next == 0xff && inputIndex < compressedLength) {
                next = compressed[inputIndex++];
                literalCount += next;
            }
        }
        uint literalRoom = min(compressedLength - inputIndex, kBslz4BlockBytes - outputIndex);
        valid = valid && literalCount <= literalRoom;
        literalCount = min(literalCount, literalRoom);
        uint literalStart = inputIndex;
        bslz4CopyDeviceToThreadgroup(
            decompressed + outputIndex,
            compressed + inputIndex,
            literalCount,
            threadIndex
        );
        inputIndex += literalCount;
        outputIndex += literalCount;
        // One byte cannot hold a match offset. The next turn reads it as a
        // token and ends the stream.
        uint remaining = compressedLength - inputIndex;
        valid = valid && remaining != 1u;
        if (remaining >= 2u) {
            ushort matchOffset = bslz4ReadWordDevice(compressed + inputIndex);
            inputIndex += 2;
            uint matchLength = 4 + token.matches;
            if (token.matches == 15) {
                uchar next = 0xff;
                while (next == 0xff && inputIndex < compressedLength) {
                    next = compressed[inputIndex++];
                    matchLength += next;
                }
                // A length that runs off the stream counts as longer than any block.
                matchLength = next == 0xff ? 0xffffu : matchLength;
            }
            // One unsigned comparison admits offsets 1 to outputIndex; any other offset has no room.
            uint matchRoom = uint(matchOffset) - 1u < outputIndex ? kBslz4BlockBytes - outputIndex : 0u;
            valid = valid && matchLength <= matchRoom;
            matchLength = min(matchLength, matchRoom);
            if (matchOffset <= literalCount) {
                bslz4CopyRepeatDeviceToThreadgroup(
                    decompressed + outputIndex,
                    compressed + literalStart + literalCount - matchOffset,
                    matchOffset,
                    matchLength,
                    threadIndex
                );
                bslz4Barrier();
            } else {
                bslz4Barrier();
                bslz4CopyOverlapThreadgroupToThreadgroup(
                    decompressed + outputIndex,
                    decompressed + outputIndex - matchOffset,
                    matchOffset,
                    matchLength,
                    threadIndex
                );
            }
            outputIndex += matchLength;
        }
    }
    bslz4Barrier();
    return valid && outputIndex == kBslz4BlockBytes;
}

// Python MPS fused full-precision uint16 bitshuffle+LZ4 decoder.
// The compressed bytes come straight from a file, so this entry point uses the
// bounded stream decoder. A block that does not decode to exactly 8192 bytes
// is reported in errors: errors[0] takes the lowest such frame of the batch
// and errors[1] one past the highest, so the host can name the frames and
// refuse the batch.
kernel void h5lz4dc_unshuffle_u16_single_block_packed_h5(
    const device uchar *compressed [[buffer(0)]],
    const device uint *chunkOffsets [[buffer(1)]],
    const device uint *blockStarts [[buffer(2)]],
    const device uint *blockCounts [[buffer(3)]],
    const device uint *blockOffsets [[buffer(4)]],
    constant uint &frameElements [[buffer(5)]],
    device ushort *output [[buffer(6)]],
    device atomic_uint *errors [[buffer(7)]],
    uint3 threadgroupPosition [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]
) {
    uint frame = threadgroupPosition.x;
    uint block = threadgroupPosition.z;
    threadgroup uchar shuffledBlock[kBslz4BlockBytes];
    if (simdgroup == 0u && block < blockCounts[frame]) {
        uint blockIndex = blockOffsets[frame] + block;
        uint header = chunkOffsets[frame] + blockStarts[blockIndex];
        uint compressedLength =
            (uint(compressed[header]) << 24u)
            | (uint(compressed[header + 1u]) << 16u)
            | (uint(compressed[header + 2u]) << 8u)
            | uint(compressed[header + 3u]);
        if (!bslz4DecompressStreamDirectBoundedToThreadgroup(
                shuffledBlock,
                compressed + header + 4u,
                compressedLength,
                lane
            ) && lane == 0u) {
            atomic_fetch_min_explicit(&errors[0], frame, memory_order_relaxed);
            atomic_fetch_max_explicit(&errors[1], frame + 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (block < blockCounts[frame]) {
        const threadgroup uint *planes =
            (const threadgroup uint *)shuffledBlock;
        // Launch contract: exactly four 32-lane SIMD groups (128 threads).
        // The fixed stride is deliberate and shared with the Python launcher.
        for (uint group = simdgroup; group < 128u; group += 4u) {
            ushort value = 0u;
            for (uint bit = 0u; bit < 16u; ++bit) {
                if (planes[bit * 128u + group] & (1u << lane)) {
                    value |= ushort(1u << bit);
                }
            }
            uint detectorIndex = block * 4096u + group * 32u + lane;
            if (detectorIndex < frameElements) {
                output[ulong(frame) * frameElements + detectorIndex] = value;
            }
        }
    }
}
