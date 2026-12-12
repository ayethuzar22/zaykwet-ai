import re

def parse_prices(text):
    result = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r'\s*([A-Za-z0-9]+)\s*=\s*([0-9]+)\s*', line)
        if not m:
            raise ValueError('Use CODE=MMK with whole digits, one product per line')
        code, price = m[1].upper(), int(m[2])
        if code in result or not 0 < price <= 1_000_000_000:
            raise ValueError('Duplicate code or invalid price: ' + code)
        result[code] = price
    return result

from pathlib import Path
import sqlite3

class ProductCatalog:
    """Local, single-seller verified price catalog. Explicit save replaces snapshot."""
    def __init__(self, path=None):
        self.path = Path(path or Path(__file__).with_name('product_catalog.sqlite3'))
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS products (code TEXT PRIMARY KEY, price INTEGER NOT NULL CHECK(price > 0))')

    def prices(self):
        with sqlite3.connect(self.path) as db:
            return dict(db.execute('SELECT code, price FROM products ORDER BY code'))

    def replace(self, text):
        prices = parse_prices(text)
        with sqlite3.connect(self.path) as db:
            db.execute('DELETE FROM products')
            db.executemany('INSERT INTO products VALUES (?,?)', prices.items())
        return prices

    def inventory(self):
        with sqlite3.connect(self.path) as db:
            db.execute('CREATE TABLE IF NOT EXISTS inventory (code TEXT PRIMARY KEY, stock INTEGER NOT NULL CHECK(stock >= 0), name TEXT NOT NULL)')
            return list(db.execute('SELECT p.code, COALESCE(i.name, ""), p.price, i.stock FROM products p LEFT JOIN inventory i ON p.code=i.code ORDER BY p.code'))

    def set_inventory(self, code, name, stock):
        code = code.strip().upper()
        if type(stock) is not int or stock < 0:
            raise ValueError('Stock must be a nonnegative integer')
        self.inventory()
        with sqlite3.connect(self.path) as db:
            db.execute('BEGIN IMMEDIATE')
            if not db.execute('SELECT 1 FROM products WHERE code=?', (code,)).fetchone():
                raise ValueError('Save product price first')
            db.execute('INSERT INTO inventory VALUES (?,?,?) ON CONFLICT(code) DO UPDATE SET stock=excluded.stock,name=excluded.name', (code,stock,name.strip()))
