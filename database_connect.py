import psycopg2

def create_conn():
    """建立与 openGauss school 数据库的连接"""
    conn = psycopg2.connect(
        database='school',      # 使用你截图里的 school 数据库
        user='gaussdb',         # 你的 Docker 用户名
        password='Gauss@1234',  # 你的密码
        host='127.0.0.1',       # 本地 IP
        port='5432'             # 本地映射端口
    )
    return conn

# 1. 连接数据库
conn = create_conn()
cur = conn.cursor()

# 2. 自动建表（大作业需要的两张表：存文件路径 + 存人脸日志）
cur.execute("""
    CREATE TABLE IF NOT EXISTS record_address (
        id SERIAL PRIMARY KEY,
        file_type VARCHAR(20),
        file_name VARCHAR(255),
        file_path TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
    CREATE TABLE IF NOT EXISTS face_recognition_log (
        id SERIAL PRIMARY KEY,
        person_name VARCHAR(255),
        confidence FLOAT,
        recognized_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
""")
conn.commit()

# 3. 验证查询
cur.execute("SELECT current_database(), current_user;")
db_name, db_user = cur.fetchone()
print(f"成功连通 openGauss！当前数据库: [{db_name}]，当前用户: [{db_user}]")

# 4. 关闭连接
cur.close()
conn.close()