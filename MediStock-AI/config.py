import os
DB = dict(host="localhost", user=os.getenv("DB_USER", "root"),
          password=os.getenv("DB_PASSWORD", ""), autocommit=False)
DB_NAME = "medistock"
