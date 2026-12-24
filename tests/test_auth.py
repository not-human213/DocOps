import hashlib
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

import auth


class AuthTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(
            patch.object(auth, "DB_PATH", Path(directory.name) / "test.sqlite3")
        )
        auth.initialize_db()
        app = FastAPI()
        app.include_router(auth.router)

        @app.get("/private")
        def private(user_id: str = Depends(auth.current_user)):
            return user_id

        self.client = self.enterContext(TestClient(app))
        self.data = {"username": " Alice ", "password": "sample passphrase"}

    def session(self, endpoint="register"):
        response = self.client.post("/auth/" + endpoint, json=self.data)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        return {"Authorization": "Bearer " + response.json()["access_token"]}

    def test_session_logout_and_basic(self):
        first = self.session()
        second = self.session("login")
        with closing(sqlite3.connect(auth.DB_PATH)) as db:
            uid, digest = db.execute(
                "SELECT user_id, password_hash FROM users"
            ).fetchone()
            self.assertTrue(digest.startswith("$argon2id$"))
            self.assertNotIn(
                first["Authorization"][7:],
                str(db.execute("SELECT * FROM sessions").fetchall()),
            )
        self.assertEqual(self.client.get("/private", headers=first).json(), uid)
        self.assertEqual(
            self.client.get("/private", auth=("alice", self.data["password"])).json(),
            uid,
        )
        self.assertEqual(
            self.client.post("/auth/logout", headers=first).status_code, 204
        )
        self.assertEqual(self.client.get("/private", headers=first).status_code, 401)
        self.assertEqual(self.client.get("/private", headers=second).json(), uid)

    def test_expiry_and_invalid_headers(self):
        headers = self.session()
        with patch("auth.time.time", return_value=9999999999):
            self.assertEqual(
                self.client.get("/private", headers=headers).status_code, 401
            )
        for value in ["", "Bearer unknown", "Basic ###"]:
            self.assertEqual(
                self.client.get(
                    "/private", headers={"Authorization": value}
                ).status_code,
                401,
            )

    def test_registration_validation(self):
        for field, value in [
            ("username", "   "),
            ("username", "a:b"),
            ("password", "weak"),
        ]:
            response = self.client.post(
                "/auth/register", json={**self.data, field: value}
            )
            self.assertEqual(response.status_code, 422)
            self.assertNotIn(self.data["password"], response.text)
        self.session()
        response = self.client.post(
            "/auth/register", json={**self.data, "username": "alice"}
        )
        self.assertEqual(response.status_code, 409)

    def test_legacy_upgrade_only_on_success(self):
        original = hashlib.sha256(b"old!").digest()
        with closing(sqlite3.connect(auth.DB_PATH)) as db:
            db.execute(
                "INSERT INTO users VALUES ('existing-id', 'alice', ?)", (original,)
            )
            db.commit()
            self.assertEqual(
                self.client.post("/auth/login", json=self.data).status_code, 401
            )
            self.assertEqual(
                db.execute("SELECT password_hash FROM users").fetchone()[0], original
            )
            self.data["password"] = "old!"
            headers = self.session("login")
            self.assertEqual(
                self.client.get("/private", headers=headers).json(), "existing-id"
            )
            self.assertTrue(
                db.execute("SELECT password_hash FROM users")
                .fetchone()[0]
                .startswith("$argon2id$")
            )
