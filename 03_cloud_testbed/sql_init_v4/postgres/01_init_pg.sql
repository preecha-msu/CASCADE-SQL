CREATE TABLE IF NOT EXISTS catalog_items (
    id SERIAL PRIMARY KEY,
    sku VARCHAR(32) NOT NULL,
    title TEXT NOT NULL,
    category VARCHAR(64) NOT NULL,
    attrs JSONB NOT NULL
);

INSERT INTO catalog_items (sku, title, category, attrs) VALUES
('BK-001', 'O''Reilly Media Rust Programming', 'books', '{"published": true, "role": "editor", "tier": 1, "tags": ["featured", "verified"]}'::jsonb),
('HL-002', 'St. John''s Wort Herbal Extract', 'health', '{"published": true, "role": "viewer", "tier": 2, "tags": ["seasonal"]}'::jsonb),
('AP-003', 'Men''s Trail Running Shoes', 'apparel', '{"published": true, "color": "navy", "price": 89.50, "tags": ["featured"]}'::jsonb),
('CS-004', 'L''Oreal Paris Vitamin C Serum', 'cosmetics', '{"published": true, "region": "ap-southeast-1", "tags": ["verified"]}'::jsonb),
('MU-005', 'Don''t Stop Believin'' Vinyl', 'music', '{"published": true, "edition": 2026, "currency": "USD"}'::jsonb);

CREATE INDEX IF NOT EXISTS idx_catalog_attrs_gin ON catalog_items USING GIN (attrs);