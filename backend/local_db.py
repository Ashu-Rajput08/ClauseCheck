"""Start a dedicated loopback PostgreSQL cluster using installed Windows binaries."""
import os
import secrets
import subprocess
from pathlib import Path

import psycopg
from psycopg import sql

LOCAL = Path(__file__).resolve().parent / ".local"
DATA = LOCAL / "postgres"
BIN = Path(os.environ.get("PG_BIN", r"C:\Program Files\PostgreSQL\18\bin"))
PORT = 15432


def start():
    LOCAL.mkdir(exist_ok=True)
    for name in ("admin", "app"):
        key = LOCAL / name
        if not key.exists():
            if DATA.exists():
                raise RuntimeError("Missing credential for existing local cluster")
            key.write_text(secrets.token_hex(32))
    admin = (LOCAL / "admin").read_text()
    password = (LOCAL / "app").read_text()
    if not (DATA / "PG_VERSION").exists():
        subprocess.run([BIN / "initdb.exe", "-D", DATA, "-U", "cc_admin",
                        "-E", "UTF8", "--locale=C", "-A", "scram-sha-256",
                        "--pwfile", LOCAL / "admin"], check=True)
    ctl = [BIN / "pg_ctl.exe", "-D", DATA]
    if subprocess.run([*ctl, "status"], stdout=subprocess.DEVNULL).returncode:
        subprocess.run([*ctl, "-l", LOCAL / "postgres.log", "-o",
                        f"-h 127.0.0.1 -p {PORT}", "-w", "start"], check=True)
    with psycopg.connect(host="127.0.0.1", port=PORT, user="cc_admin",
                         password=admin, dbname="postgres", autocommit=True) as conn:
        if not conn.execute("SELECT 1 FROM pg_roles WHERE rolname='cc_app'").fetchone():
            conn.execute(sql.SQL("CREATE ROLE cc_app LOGIN PASSWORD {}").format(sql.Literal(password)))
        if not conn.execute("SELECT 1 FROM pg_database WHERE datname='clausecheck'").fetchone():
            conn.execute("CREATE DATABASE clausecheck OWNER cc_app")


if __name__ == "__main__":
    start()
