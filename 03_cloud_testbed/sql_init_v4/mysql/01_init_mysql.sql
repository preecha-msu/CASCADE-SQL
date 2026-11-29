CREATE TABLE IF NOT EXISTS wp_posts (
    ID INT AUTO_INCREMENT PRIMARY KEY,
    post_title VARCHAR(255) NOT NULL,
    post_type VARCHAR(32) NOT NULL,
    post_status VARCHAR(32) NOT NULL
);

INSERT INTO wp_posts (post_title, post_type, post_status) VALUES
('O''Reilly Cloud Security Guide', 'product', 'publish'),
('Sean O''Connor Audio Interface', 'product', 'publish'),
('Enterprise Serverless Architecture', 'post', 'publish'),
('Seasonal Sale Banner', 'page', 'private');