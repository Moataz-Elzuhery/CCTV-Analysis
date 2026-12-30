"""Password hashing (scrypt) and multi-user department RBAC helpers.

Uses only the Python standard library (`hashlib.scrypt` + `secrets.compare_digest`).

Usage (create or update a department manager account):
    python -m src.backend.auth --username ops_mgr --password SECRET --department operations
    python -m src.backend.auth --username cs_mgr  --password SECRET --department customer_service
    python -m src.backend.auth --username admin   --password SECRET --department all
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import secrets

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.backend.db import DashboardUser, create_db_engine, init_db, make_session_factory

VALID_DEPARTMENTS = ("all", "operations", "customer_service", "food_safety")
_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=bytes.fromhex(salt),
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
    ).hex()
    return f"scrypt${salt}${digest}"


def verify_password(password: str, stored_hash: str) -> bool:
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "scrypt":
        return False
    _, salt_hex, expected_hex = parts
    try:
        salt = bytes.fromhex(salt_hex)
    except ValueError:
        return False
    actual_hex = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
    ).hex()
    return secrets.compare_digest(actual_hex, expected_hex)


def create_or_update_user(
    session: Session,
    username: str,
    password: str,
    department: str = "all",
    *,
    is_active: bool = True,
) -> DashboardUser:
    clean_user = username.strip()
    if not clean_user:
        raise ValueError("Username must not be blank")
    if not password:
        raise ValueError("Password must not be blank")
    if department not in VALID_DEPARTMENTS:
        raise ValueError(f"Invalid department {department!r}; choose from {VALID_DEPARTMENTS}")

    existing = session.scalars(
        select(DashboardUser).where(DashboardUser.username == clean_user)
    ).first()
    pw_hash = hash_password(password)
    if existing is None:
        user = DashboardUser(
            username=clean_user,
            password_hash=pw_hash,
            department=department,
            is_active=is_active,
        )
        session.add(user)
    else:
        existing.password_hash = pw_hash
        existing.department = department
        existing.is_active = is_active
        user = existing
    session.commit()
    session.refresh(user)
    return user


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or update a Remas dashboard user")
    parser.add_argument("--username", required=True)
    parser.add_argument(
        "--password",
        default=None,
        help="password (omit to enter securely via hidden prompt)",
    )
    parser.add_argument("--department", default="all", choices=VALID_DEPARTMENTS)
    parser.add_argument("--database-url", default=None, help="override DATABASE_URL")
    args = parser.parse_args()

    password = args.password if args.password is not None else getpass.getpass("Password: ")

    engine = create_db_engine(args.database_url)
    init_db(engine)
    SessionLocal = make_session_factory(engine)
    with SessionLocal() as session:
        user = create_or_update_user(session, args.username, password, args.department)
    print(f"Saved user '{user.username}' (department={user.department}, active={user.is_active})")


if __name__ == "__main__":
    main()
