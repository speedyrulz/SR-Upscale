# Worker protocol, version 1

How the application talks to `srup-worker` on a rented machine. The application runs
`ssh ... /opt/srup/bin/srup-worker connect --socket /run/srup/worker.sock`, whose standard input and output carry this protocol. `connect` only passes
bytes between SSH and the worker process (`srup-worker serve`) over a Unix socket, so losing SSH does not stop the work.

What it must guarantee:

- A dropped connection never causes a finished picture to be computed or sent again in whole. (Results are held in
  memory: if the worker itself ends, what was not acknowledged is lost and computed again. `boot` in `welcome` shows it.)
- A picture or result damaged or cut short on the way is never used.
- Nothing the other side sends can make the worker allocate without limit, crash, or read and write files of its choosing.
- The original file, its name and its metadata are never sent. Pictures are known by an id the client makes up.

## Bytes

Each side first sends the 8 bytes `SRUPWK1\n`. The client skips anything before it (a login message), up to 64 KiB.
Then frames, in both directions, independently:

| Field | Type |
| --- | --- |
| header length H | uint32, little-endian, 2 to 1 MiB |
| data length D | uint32, little-endian, 0 to 32 MiB |
| header | H bytes, a UTF-8 JSON object with a string `type` |
| data | D bytes |

A length over its limit, bad JSON, or a missing or wrongly typed field is a protocol error: the worker sends `error` with
code `protocol` and closes the connection. Its pictures stay. Unknown fields are ignored; an unknown `type` is answered with
`error` code `unknown_type` and the connection goes on. A first frame that is not `hello`, a second `hello` and wrong first bytes
are protocol errors too.

One client at a time. A new connection replaces the old one, which may be a dead SSH session.

## Pixels and parts

A picture travels as parts: rectangles that cover it once, without overlap, each side at most 2048 pixels, in row-major
order: `index = row * columns + column`, `columns = ceil(width / 2048)`. Parts start at multiples of 2048; only the last column and
row are smaller. Each part is one frame.

- **Input:** 8-bit RGB. `codec` is `raw` (3 bytes per pixel, rows without padding) or `webp` (lossless).
- **Result:** the blended model layer as fixed point with 8 + L bits, L being `low_bits`: 0, 4 or 8. For a value v, blended as
  float32: `f = min(max(v * 255, 0), 255)`, `hi = floor(f)`, `lo = min(floor((f - hi) * 2^L), 2^L - 1)`. So `hi` is always
  exactly the engine's own 8-bit result. The data is `hi` as raw or lossless WebP (`hi_bytes` long), then the `lo` values in
  the order of the raw pixels: L = 8 one byte each; L = 4 two to a byte, the first in the low half, an odd last one padded with 0.
  The reader uses `(hi + (lo + 0.5) / 2^L) / 255`, or `hi / 255` for L = 0.
- **Result as JPEG:** with `codec` `jpeg` and L = 0, the data is `hi` as a baseline JPEG of the size of the part: 8 bits, YCbCr, 4:4:4, one
  scan, at libjpeg's `quality`. This is the only way in which something is lost. Parts start at multiples of the 8 pixels of a JPEG block, so
  they show no seams beyond those of any JPEG. The client takes nothing else for it: another size or kind of JPEG, one cut short, or one
  with a warning from the decoder is a damaged part.

Every part has `sha256` (lower-case hex) of its data as sent.

## From the client

| `type` | Fields | Meaning |
| --- | --- | --- |
| `hello` | `protocol` (1), `app` (version text) | First frame. Another protocol number: `error` code `version`, then close |
| `load` | `model`: `int8`, `flash-int8` or `bf16`; `vae`: `vae` or `taef1`; `vae_precision`: `fp16` or `bf16`; `int8_path`: `auto`, `fused` or `dequant` | Downloads if needed, then loads. The same settings again: `loaded` at once. Refused (`busy`) while pictures are queued or running with other settings |
| `picture` | `id`, `width`, `height`, `sha256` (of the raw RGB pixels), `scale`, `creativity`, `timestep`, `overlap`, `attention`: `default`, `flash2`, `mea` or `int8`; `exact_input` (bool), `seed`, `tiling`: `area`, `fitted`, `grid1024` or `whole`; `tile_pipeline` (bool), `low_bits`, `codec` wanted for the result: `raw`, `webp` or `jpeg`; with `jpeg` also `quality` | Announces a picture |
| `picture_part` | `id`, `index`, `codec`, `sha256`; data | One input part |
| `get` | `id`, `parts` (list of indices) | Asks for result parts again |
| `ack` | `id` | The result is safely stored: forget it. Also for an unknown id |
| `cancel` | `id`, or no `id` for all | Stops and forgets; finished results too |
| `ping` | `n` | Answered by `pong`. Sent at least every 15 s |

`id` is 1 to 64 characters of `A-Z a-z 0-9 _ -`. `picture` again with the same id and fields changes nothing and is answered with
`state`; with other fields it is `error` code `id_in_use`.

Ranges: `scale` 1, 2 or 4; `creativity` 0 to 8; `overlap` between 0 and 1, both excluded; `timestep` 0 to 1,000,000; `quality` 1 to 100;
`n` and `seed` are integers. A value outside its range or list, or `jpeg` with `low_bits` over 0, is `error` code `invalid`; an unknown part
codec, and `jpeg` for an input part, is `bad_part`.

`jpeg` is asked for only when `welcome.codecs` names it. A worker of 0.6.0 or before does not send that field, and would answer `invalid`;
nothing else in the protocol differs, so its number is still 1. The client then asks for `webp` or `raw`.

`tiling` is taken literally: `area` and `fitted` always mean tiles. The application's own "whole picture if the card is large
enough" is the client's choice to make, from `welcome.gpu`, by asking for `whole`. `area` is tiles fitted by their area, which differ
in size, and an `overlap` below 0.10 counts as 0.10 with it; `fitted` is the tiles of application versions up to 0.5.0. A worker from
before `area` answers it with `error` code `invalid`, and nothing else in the protocol differs, so its number is still 1; `welcome.api`
is 111 (the image of 0.6.0) or more from a worker that knows it (9 before).

An input part the worker already has is ignored. `get` before the result is there, or with an index that does not exist, is `invalid`.
`ack` of an unfinished picture forgets it, like `cancel`. `cancel` does not stop a load.

## From the worker

| `type` | Fields | Meaning |
| --- | --- | --- |
| `welcome` | `protocol`, `worker` (version), `api`, `boot` (random text, new each time the worker starts), `watchdog` (`ok`, `no_key`, `failing`, or null when unknown), `gpu` (`name`, `memory`, `compute`, `driver`) or null, `limits` (`pictures`, `pixels_in`, `pixels_out`, `result_bytes`), `codecs` (list of those a result can have), `loaded` (as below) or null, `pictures` (list of `state`) | Answers `hello`. All that a reconnecting client needs |
| `loading` | `stage`: `download`, `verify` or `load`; `file`, `done`, `total` | At most 4 a second |
| `loaded` | The `load` settings, and `binding` | The model is ready |
| `state` | `id`, `state`: `receiving`, `queued`, `running`, `done`, `failed`; `missing` (input part indices, while `receiving`); `tiles_done`, `tiles`; when `done`: the fields of `result`; when `failed`: `code`, `message` | On every change of state and every finished tile |
| `result` | `id`, `width`, `height`, `parts` (count), `low_bits`, `seconds`, `binding` | Finished; the parts follow at once |
| `result_part` | `id`, `index`, `codec`, `hi_bytes`, `sha256`; data | One result part |
| `pong` | `n` | May overtake or follow any other frame |
| `error` | `code`, `message`, `id` if about a picture, and `index` with `bad_part` | |

`binding` is what identifies the model that made the pixels (the engine's `ModelBinding`): file names, fingerprints, INT8 path,
timestep, attention and VAE precision, plus the engine version. Its names are those of the result's record; `timestep` and
`attention` are null in `loaded`. The application needs it to write the result's record.

`gpu.memory` is in bytes, `gpu.compute` a text such as "8.9". Results always use the codec asked for in `picture`.

Error codes: `protocol`, `version`, `unknown_type`, `invalid` (a value out of range), `too_large`, `limit`, `busy`, `id_in_use`, `unknown_id`,
`bad_part` (hash, size or codec; send it again), `bad_picture` (hash of the whole; the picture goes back to `receiving` with every part
missing), `not_loaded`, `download`, `out_of_memory`, `device_lost`, `engine`.

## Order and flow

- Pictures run in the order they were completed. `picture` may come before `load` has finished, but not before `load` was sent.
- `limits.pictures` counts every picture the worker holds, failed ones too, until `ack` or `cancel`. One too many: `error` code `limit`.
  Also refused: a side over 65536 (`too_large`), over 2 GiB of input waiting (`limit`), tiles that would take over 8 GiB (`too_large`).
  When unacknowledged results reach `limits.result_bytes`, the next picture waits.
- Frames may be mixed: input parts of one picture arrive while another runs and a third's result leaves. The worker never stops
  reading because it is writing. It answers `ping` within a second unless a frame being sent is in the way.
- A `load` with other settings replaces a load in progress. If a load fails, queued pictures fail with `not_loaded`; pictures still
  being received stay. `welcome` does not tell of a load in progress: send `load` again, which is harmless.
- A client that does not read is disconnected once 2000 small frames wait for it.
- After reconnecting, the client compares `welcome.pictures` with its own list, sends missing input parts, asks with `get` for the
  result parts it lacks, and acknowledges what it has. The worker sends no result part again unasked: a result that was
  `done` before the connection is sent only by `get`.
- `device_lost`: every unfinished picture fails and the model is unloaded. The client decides whether to `load` again.

## What the client must do so that no money is wasted

- **Leftovers.** After `welcome`, before `load`, `cancel` every picture it does not know. They count towards the limits and would block
  the queue. `limit` when it holds no picture of its own is a failure, not a reason to wait.
- **No progress.** `pong` is not progress. If nothing advances (no new tile, state, part or `loading` figure) for 10 minutes while work is
  waiting, give up and destroy the machine.
- **A picture that ends the worker.** When `boot` changes while a picture was running, that picture may be the cause: at most two attempts.
- **Refusals.** Send a picture's parts only after its `state` reply, so that no late error is taken for a new attempt's.
- **`device_lost`, or giving up:** first fetch the results that are `done`; they are still there.
- **`watchdog`** `no_key` or `failing`: the machine cannot be relied on to destroy itself. The client must make sure that it destroys
  the machine itself and checks that it is gone. The app warns and finishes the run first; the test client gives up at once.
  null: unknown (the test client gives up on that too, unless it is run with `--no-watchdog-needed`).

## Contact file

`serve --contact-file <path>` creates that file, or sets its time, whenever a valid frame arrives, and never otherwise. It does not while
work is stalled: a model loading or a picture running with no progress for 10 minutes. The machine's watchdog destroys the machine when
the file gets too old. The watchdog is a separate program, so a hung worker cannot keep the machine alive.

`serve --watchdog-file <path>`: a file in which the watchdog keeps one word, its own state, passed on as `welcome.watchdog`. A file
that is missing, older than a minute or holds anything else gives null.
