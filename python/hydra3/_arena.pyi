from collections.abc import Buffer

class Arena:
    def __init__(self, seeds: list[int], workers: int = 4) -> None: ...
    def enable_telemetry(self) -> None: ...
    def telemetry(self) -> tuple[tuple[str, int], ...] | None: ...
    def batch(self) -> tuple[bytearray, bytearray, bytearray, bytearray]: ...
    def step(self, ids: Buffer) -> None: ...
    def outcomes(self) -> list[tuple[int, list[int], list[int]]]: ...

def index_mjai_corpus(
    root_dir: str,
    seed: int,
    val_games: int,
    manifest_path: str | None = None,
) -> tuple[list[str], list[str], int, int, int]: ...
def replay_mjai_bytes(
    raw: bytes,
) -> tuple[
    bytes,
    bytes,
    list[int],
    list[int],
    list[int],
    list[float],
    list[int],
    list[int],
]: ...

class MjaiStream:
    def __init__(
        self,
        paths: list[str],
        chunk_decisions: int,
        max_action_rows: int,
        num_workers: int = 0,
        start_game: int = 0,
        shuffle_seed: int | None = None,
        start_decision: int = 0,
    ) -> None: ...
    def next_into(
        self,
        tokens_buf: Buffer,
        actions_buf: Buffer,
        offsets_buf: Buffer,
        legal_buf: Buffer,
        chosen_buf: Buffer,
        targets_buf: Buffer,
        forced_buf: Buffer,
    ) -> tuple[int, int, int, int, int, int, int] | None: ...
    def close(self) -> None: ...
