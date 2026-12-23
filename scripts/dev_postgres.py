"""Run PostgreSQL locally WITHOUT Docker, using the binaries bundled with the `pgserver` pip package.

    pip install -r requirements-dev.txt
    python -m scripts.dev_postgres start | stop | status

User, password, port and database name come from DATABASE_URL. Data lives in ~/.ai_shopping_agent/pgdata.
For development only.
"""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import psycopg
from psycopg import sql
from sqlalchemy.engine import URL, make_url

from app.config import DEFAULT_STORAGE, get_settings


def _bin(name: str) -> str:
    from pgserver._commands import POSTGRES_BIN_PATH
    return str(Path(POSTGRES_BIN_PATH) / name)


def is_running(data_dir: Path) -> bool:
    return subprocess.run([_bin("pg_ctl"), "-D", str(data_dir), "status"], capture_output=True).returncode == 0


def start(url: URL, data_dir: Path) -> None:
    if url.host not in ("localhost", "127.0.0.1"):
        raise SystemExit(f"DATABASE_URL trỏ tới {url.host}; script này chỉ dùng cho localhost.")
    if not (data_dir / "PG_VERSION").exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        fd, pwfile = tempfile.mkstemp()
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(url.password or "")
            subprocess.run(
                [_bin("initdb"), "-D", str(data_dir), "-U", url.username, f"--pwfile={pwfile}",
                 "--auth=scram-sha-256", "--encoding=UTF8", "--locale=C"],
                check=True, stdout=subprocess.DEVNULL,
            )
        finally:
            os.unlink(pwfile)
    if not is_running(data_dir):
        # DEVNULL: the child postgres process must not hold the calling shell's pipes.
        subprocess.run(
            [_bin("pg_ctl"), "-D", str(data_dir), "-l", str(data_dir / "server.log"), "-w",
             "-o", f"-p {url.port or 5432} -c listen_addresses=127.0.0.1", "start"],
            check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    admin = url.set(drivername="postgresql", database="postgres", host="127.0.0.1")
    with psycopg.connect(admin.render_as_string(hide_password=False), autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (url.database,)).fetchone():
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(url.database)))


def stop(data_dir: Path) -> None:
    if is_running(data_dir):
        subprocess.run([_bin("pg_ctl"), "-D", str(data_dir), "-m", "fast", "-w", "stop"],
                       check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["start", "stop", "status"])
    action = parser.parse_args().action
    data_dir = DEFAULT_STORAGE / "pgdata"
    url = make_url(get_settings().database_url)
    if action == "start":
        start(url, data_dir)
        print(f"PostgreSQL đang chạy: {url.render_as_string()}")
    elif action == "stop":
        stop(data_dir)
        print("PostgreSQL đã dừng.")
    else:
        print("đang chạy" if is_running(data_dir) else "đã dừng")


if __name__ == "__main__":
    main()
