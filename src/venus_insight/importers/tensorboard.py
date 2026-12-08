"""Standalone TensorBoard event-file importer writing Schema v1 Parquet runs."""

from __future__ import annotations

import struct
from pathlib import Path

from venus_insight.ingest.client import InsightClient


def _infer_step_key(tag: str) -> str:
    if tag.startswith("rollout/"):
        return "rollout/step"
    if tag.startswith("eval/"):
        return "eval/step"
    return "train/step"


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    while pos < len(buf):
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("Truncated varint")


def _parse_event_scalars(payload: bytes) -> tuple[float, int, list[tuple[str, float]]]:
    wall_time = 0.0
    step = 0
    scalars: list[tuple[str, float]] = []
    pos = 0
    end = len(payload)
    while pos < end:
        tag_wire, pos = _read_varint(payload, pos)
        field_num = tag_wire >> 3
        wire_type = tag_wire & 7
        if field_num == 1 and wire_type == 1:  # wall_time double
            wall_time = struct.unpack_from("<d", payload, pos)[0]
            pos += 8
        elif field_num == 2 and wire_type == 0:  # step int64
            step, pos = _read_varint(payload, pos)
        elif field_num == 5 and wire_type == 2:  # summary
            length, pos = _read_varint(payload, pos)
            summary_bytes = payload[pos : pos + length]
            pos += length
            spos = 0
            while spos < len(summary_bytes):
                stw, spos = _read_varint(summary_bytes, spos)
                sfn, swt = stw >> 3, stw & 7
                if sfn == 1 and swt == 2:  # Summary.Value
                    vlen, spos = _read_varint(summary_bytes, spos)
                    vbytes = summary_bytes[spos : spos + vlen]
                    spos += vlen
                    vpos = 0
                    tag_name = ""
                    simple_val: float | None = None
                    while vpos < len(vbytes):
                        vtw, vpos = _read_varint(vbytes, vpos)
                        vfn, vwt = vtw >> 3, vtw & 7
                        if vfn == 1 and vwt == 2:
                            tlen, vpos = _read_varint(vbytes, vpos)
                            tag_name = vbytes[vpos : vpos + tlen].decode("utf-8", errors="replace")
                            vpos += tlen
                        elif vfn == 2 and vwt == 5:
                            simple_val = struct.unpack_from("<f", vbytes, vpos)[0]
                            vpos += 4
                        elif vwt == 0:
                            _, vpos = _read_varint(vbytes, vpos)
                        elif vwt == 1:
                            vpos += 8
                        elif vwt == 2:
                            slen, vpos = _read_varint(vbytes, vpos)
                            vpos += slen
                        elif vwt == 5:
                            vpos += 4
                        else:
                            break
                    if tag_name and simple_val is not None:
                        scalars.append((tag_name, float(simple_val)))
                elif swt == 0:
                    _, spos = _read_varint(summary_bytes, spos)
                elif swt == 1:
                    spos += 8
                elif swt == 2:
                    slen, spos = _read_varint(summary_bytes, spos)
                    spos += slen
                elif swt == 5:
                    spos += 4
                else:
                    break
        elif wire_type == 0:
            _, pos = _read_varint(payload, pos)
        elif wire_type == 1:
            pos += 8
        elif wire_type == 2:
            slen, pos = _read_varint(payload, pos)
            pos += slen
        elif wire_type == 5:
            pos += 4
        else:
            break
    return wall_time, step, scalars


def import_tensorboard_dir(tb_dir: str | Path, output_dir: str | Path, *, run_id: str) -> int:
    """Import TFEvent files from tb_dir into a clean Venus Insight Parquet run (zero tensorflow dep)."""
    src = Path(tb_dir)
    event_files = sorted(p for p in src.rglob("events.out.tfevents.*") if p.is_file())
    grouped: dict[tuple[str, int], tuple[float, dict[str, float]]] = {}
    for ef in event_files:
        data = ef.read_bytes()
        pos = 0
        while pos + 12 <= len(data):
            length = struct.unpack_from("<Q", data, pos)[0]
            pos += 12  # length + masked_crc
            if pos + length + 4 > len(data):
                break
            payload = data[pos : pos + length]
            pos += length + 4
            try:
                wt, step, scalars = _parse_event_scalars(payload)
            except (ValueError, struct.error, IndexError):
                continue
            for tag, val in scalars:
                sk = _infer_step_key(tag)
                key = (sk, step)
                ts, bucket = grouped.get(key, (wt, {}))
                bucket[tag] = val
                grouped[key] = (max(ts, wt), bucket)

    client = InsightClient(
        output_dir,
        run_id,
        metadata={"source": "tensorboard", "source_dir": str(src)},
        background=False,
    )
    count = 0
    for (sk, step), (ts, metrics) in sorted(grouped.items(), key=lambda kv: (kv[1][0], kv[0][1])):
        client.emit_metrics(metrics, step=step, step_key=sk, ts=ts or None)
        count += len(metrics)
    client.close()
    return count
