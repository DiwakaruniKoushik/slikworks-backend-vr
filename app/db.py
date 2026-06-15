"""
MongoDB connection lifecycle.

Mirrors the HARA backend's db.py. Same Mongo cluster, same database
(`fmea_db`) — the verification backend reads HARA data directly and
writes its own collection (`verification_reviews`) into the same DB.
"""

from motor.motor_asyncio import AsyncIOMotorClient
from app.config import settings


class Database:
    client: AsyncIOMotorClient = None


db = Database()


async def get_database():
    return db.client[settings.DATABASE_NAME]


async def connect_to_mongo():
    db.client = AsyncIOMotorClient(settings.MONGODB_URL)
    print("Connected to Mongo")


async def close_mongo_connection():
    db.client.close()
    print("Closed MongoDB Connection")