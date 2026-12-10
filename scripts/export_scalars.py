#!/usr/bin/env python3
"""Export tensorboardX scalar events to CSV without installing TensorBoard/TensorFlow."""
import argparse
import csv
from pathlib import Path
import struct
from tensorboardX.proto.event_pb2 import Event


def scalar_rows(logdir):
    files = sorted(logdir.rglob('events.out.tfevents.*'))
    if not files:
        raise FileNotFoundError(f'No event files under {logdir}')
    for path in files:
        with path.open('rb') as stream:
            while True:
                header = stream.read(12)
                if not header:
                    break
                if len(header) != 12:
                    raise ValueError(f'Incomplete record header in {path}; stop the writer and retry')
                length = struct.unpack('<Q', header[:8])[0]
                if length > 256 * 1024 * 1024:
                    raise ValueError(f'Unexpected event size in {path}')
                data = stream.read(length)
                crc = stream.read(4)
                if len(data) != length or len(crc) != 4:
                    raise ValueError(f'Incomplete event in {path}; stop the writer and retry')
                event = Event.FromString(data)
                for value in event.summary.value:
                    if value.HasField('simple_value'):
                        yield dict(run=str(path.parent.relative_to(logdir)), event_file=path.name,
                                   tag=value.tag, step=event.step, wall_time=event.wall_time,
                                   value=value.simple_value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logdir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fields = ['run', 'event_file', 'tag', 'step', 'wall_time', 'value']
    # Read completely before opening output, so incomplete input does not replace an existing CSV.
    rows = list(scalar_rows(args.logdir))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f'{len(rows)} scalar rows exported to {args.output}')


if __name__ == '__main__':
    main()
