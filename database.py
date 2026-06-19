import aiosqlite
import os
import datetime
from logger_config import logger

DB_PATH = os.getenv("DB_PATH", "anpr_database.db")

async def init_db():
    """Initialize the SQLite database with production schema."""
    async with aiosqlite.connect(DB_PATH) as db:
        # 1. Owners Table
        await db.execute('''
            CREATE TABLE IF NOT EXISTS owners (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                contact TEXT
            )
        ''')
        
        # 2. Vehicles Table
        await db.execute('''
            CREATE TABLE IF NOT EXISTS vehicles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plate_number TEXT UNIQUE NOT NULL,
                owner_id INTEGER,
                is_blacklisted BOOLEAN DEFAULT 0,
                FOREIGN KEY (owner_id) REFERENCES owners(id)
            )
        ''')
        
        # 3. Detection Events Table
        # camera_id column added so each event records which camera saw the plate
        await db.execute('''
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                vehicle_id INTEGER,
                plate_text TEXT,
                confidence REAL,
                crop_path TEXT,
                camera_id TEXT DEFAULT 'Unknown',
                vehicle_type TEXT DEFAULT 'Car',
                FOREIGN KEY (vehicle_id) REFERENCES vehicles(id)
            )
        ''')

        # 4. Review Queue (Active Learning)
        await db.execute('''
            CREATE TABLE IF NOT EXISTS review_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_path TEXT NOT NULL,
                prediction TEXT,
                corrected_text TEXT,
                confidence REAL,
                fuzzy_score REAL,
                reviewed BOOLEAN DEFAULT 0,
                approved BOOLEAN DEFAULT 0,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                camera_id TEXT,
                track_id TEXT,
                model_version TEXT
            )
        ''')

        # Migrate existing DB: add camera_id and vehicle_type to detections if they don't exist yet
        try:
            await db.execute("ALTER TABLE detections ADD COLUMN camera_id TEXT DEFAULT 'Unknown'")
        except Exception:
            pass  # Column already exists
        try:
            await db.execute("ALTER TABLE detections ADD COLUMN vehicle_type TEXT DEFAULT 'Car'")
        except Exception:
            pass  # Column already exists

        # Performance indexes
        await db.execute("CREATE INDEX IF NOT EXISTS idx_detections_plate ON detections(plate_text)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_detections_ts ON detections(timestamp)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_review_track ON review_queue(track_id)")
        await db.execute("CREATE INDEX IF NOT EXISTS idx_review_reviewed ON review_queue(reviewed)")

        # Seed some data if empty
        cursor = await db.execute("SELECT COUNT(*) FROM owners")
        if (await cursor.fetchone())[0] == 0:
            await db.execute("INSERT INTO owners (name, contact) VALUES (?, ?)", ("Shakeel Ahmed", "0300-1234567"))
            await db.execute("INSERT INTO vehicles (plate_number, owner_id, is_blacklisted) VALUES (?, ?, ?)", ("BLG191", 1, 1))
            logger.info("Database seeded with initial data.")
            
        await db.commit()
    logger.info(f"Database initialized at {DB_PATH}")

async def get_vehicle_info(plate_text: str):
    """Retrieve vehicle and owner info for a given plate."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute('''
            SELECT v.*, o.name as owner_name 
            FROM vehicles v
            LEFT JOIN owners o ON v.owner_id = o.id
            WHERE v.plate_number = ?
        ''', (plate_text,)) as cursor:
            return await cursor.fetchone()

async def log_detection_event(plate_text: str, confidence: float, crop_path: str = None, camera_id: str = "Unknown", vehicle_type: str = "Car"):
    """Log a detection event, linking to vehicle if known."""
    async with aiosqlite.connect(DB_PATH) as db:
        # Try to find vehicle record
        async with db.execute("SELECT id FROM vehicles WHERE plate_number = ?", (plate_text,)) as cursor:
            row = await cursor.fetchone()
            vehicle_id = row[0] if row else None
            
        await db.execute('''
            INSERT INTO detections (vehicle_id, plate_text, confidence, crop_path, camera_id, vehicle_type)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (vehicle_id, plate_text, confidence, crop_path, camera_id, vehicle_type))
        await db.commit()
        logger.info(f"Event Logged: {plate_text} (Type: {vehicle_type}, Conf: {confidence:.2f}, Cam: {camera_id})")

async def get_recent_events(seconds: int = 60):
    """Fetch plates logged in the last N seconds.
    
    Uses UTC comparison consistently with SQLite's CURRENT_TIMESTAMP which stores UTC.
    """
    now_limit = (datetime.datetime.utcnow() - datetime.timedelta(seconds=seconds)).strftime("%Y-%m-%d %H:%M:%S")
    async with aiosqlite.connect(DB_PATH) as db:
        async with db.execute('''
            SELECT plate_text, timestamp 
            FROM detections 
            WHERE timestamp >= ?
        ''', (now_limit,)) as cursor:
            rows = await cursor.fetchall()
            return [(row[0], row[1]) for row in rows]

async def log_review_sample(image_path, prediction, confidence, fuzzy_score, track_id, camera_id="Unknown", model_v="v1"):
    """Insert a hard sample into the review queue for active learning.
    
    Prevents duplicate entries for the same track_id if already pending review.
    """
    async with aiosqlite.connect(DB_PATH) as db:
        # Deduplication: skip if this track_id already has a pending (unreviewed) entry
        async with db.execute(
            "SELECT id FROM review_queue WHERE track_id = ? AND reviewed = 0",
            (track_id,)
        ) as cursor:
            if await cursor.fetchone():
                logger.debug(f"Review queue dedup: skipping duplicate for track {track_id}")
                return

        await db.execute('''
            INSERT INTO review_queue (image_path, prediction, confidence, fuzzy_score, track_id, camera_id, model_version)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (image_path, prediction, confidence, fuzzy_score, track_id, camera_id, model_v))
        await db.commit()
        logger.info(f"Active Learning: Sample queued for review (Track: {track_id}, Cam: {camera_id})")

async def get_all_owners():
    """Fetch all owners from the database."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("SELECT * FROM owners ORDER BY name ASC") as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]

async def add_owner(name: str, contact: str = None):
    """Add a new owner and return their ID."""
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute(
            "INSERT INTO owners (name, contact) VALUES (?, ?)",
            (name, contact)
        )
        await db.commit()
        return cursor.lastrowid

async def register_vehicle(plate_number: str, owner_name: str = None, contact: str = None, is_blacklisted: bool = False):
    """Register or update a vehicle and its owner's details."""
    async with aiosqlite.connect(DB_PATH) as db:
        owner_id = None
        if owner_name:
            # Find or create owner
            async with db.execute("SELECT id FROM owners WHERE name = ?", (owner_name,)) as cursor:
                row = await cursor.fetchone()
                if row:
                    owner_id = row[0]
                    # Update contact info if provided
                    if contact:
                        await db.execute("UPDATE owners SET contact = ? WHERE id = ?", (contact, owner_id))
                else:
                    cursor = await db.execute("INSERT INTO owners (name, contact) VALUES (?, ?)", (owner_name, contact))
                    owner_id = cursor.lastrowid

        # Check if vehicle exists
        async with db.execute("SELECT id FROM vehicles WHERE plate_number = ?", (plate_number,)) as cursor:
            row = await cursor.fetchone()
            if row:
                await db.execute(
                    "UPDATE vehicles SET owner_id = ?, is_blacklisted = ? WHERE plate_number = ?",
                    (owner_id, 1 if is_blacklisted else 0, plate_number)
                )
            else:
                await db.execute(
                    "INSERT INTO vehicles (plate_number, owner_id, is_blacklisted) VALUES (?, ?, ?)",
                    (plate_number, owner_id, 1 if is_blacklisted else 0)
                )
        await db.commit()

async def delete_vehicle(plate_number: str):
    """Delete a vehicle registration."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("DELETE FROM vehicles WHERE plate_number = ?", (plate_number,))
        await db.commit()

async def delete_owner(owner_id: int):
    """Delete an owner and unmatch their vehicles."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("UPDATE vehicles SET owner_id = NULL WHERE owner_id = ?", (owner_id,))
        await db.execute("DELETE FROM owners WHERE id = ?", (owner_id,))
        await db.commit()

async def get_registered_vehicles():
    """Fetch all registered vehicles with owner info."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute('''
            SELECT v.*, o.name as owner_name, o.contact as owner_contact
            FROM vehicles v
            LEFT JOIN owners o ON v.owner_id = o.id
            ORDER BY v.plate_number ASC
        ''') as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]
