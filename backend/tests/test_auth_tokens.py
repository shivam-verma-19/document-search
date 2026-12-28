import base64
import hashlib
import hmac
import json
import time

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import HTTPException
from jwt.algorithms import RSAAlgorithm

from backend.app import auth

ISSUER = "https://cognito-idp.ap-south-1.amazonaws.com/pool"


@pytest.fixture
def key(monkeypatch):
    from backend.app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "aws_region", "ap-south-1")
    monkeypatch.setattr(settings, "cognito_user_pool_id", "pool")
    monkeypatch.setenv("COGNITO_CLIENT_ID", "client")

    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = json.loads(RSAAlgorithm.to_jwk(private.public_key()))
    client = auth.CognitoJWKClient("https://example.invalid/jwks")
    monkeypatch.setattr(
        client, "_get_jwks", lambda **kw: {"keys": [{**public, "kid": "k1"}]}
    )
    monkeypatch.setattr(auth, "JWK_CLIENT", client)
    return private


def _claims(**over):
    return {
        "sub": "u",
        "iss": ISSUER,
        "exp": int(time.time()) + 60,
        "token_use": "access",
        "client_id": "client",
        **over,
    }


def _rs256(key, claims):
    return jwt.encode(claims, key, algorithm="RS256", headers={"kid": "k1"})


def test_valid_token(key):
    assert auth.verify_token(_rs256(key, _claims()))["sub"] == "u"


def test_expired_token_rejected(key):
    with pytest.raises(HTTPException) as exc:
        auth.verify_token(_rs256(key, _claims(exp=1)))
    assert exc.value.status_code == 401


def test_hs256_signed_with_public_key_rejected(key):
    der = key.public_key().public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    # Built by hand: PyJWT itself refuses to sign with a public key.
    def b64(raw):
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    head = b64(json.dumps({"alg": "HS256", "kid": "k1"}).encode())
    signing_input = f"{head}.{b64(json.dumps(_claims()).encode())}"
    mac = hmac.new(der, signing_input.encode(), hashlib.sha256).digest()
    forged = f"{signing_input}.{b64(mac)}"
    with pytest.raises(HTTPException) as exc:
        auth.verify_token(forged)
    assert exc.value.status_code == 401
