DROP DATABASE IF EXISTS medistock;
CREATE DATABASE medistock;
USE medistock;
CREATE TABLE users (id INT AUTO_INCREMENT PRIMARY KEY, username VARCHAR(50) UNIQUE, password_hash VARCHAR(255));
CREATE TABLE suppliers (supplier_id INT PRIMARY KEY, name VARCHAR(100), phone VARCHAR(30),
  email VARCHAR(100), address VARCHAR(200), lead_days DOUBLE);
CREATE TABLE medicines (medicine_id INT AUTO_INCREMENT PRIMARY KEY, name VARCHAR(100) NOT NULL,
  category VARCHAR(50), selling_price DECIMAL(10,2), supplier_id INT, active TINYINT DEFAULT 1,
  FOREIGN KEY (supplier_id) REFERENCES suppliers(supplier_id));
CREATE TABLE batches (batch_id INT AUTO_INCREMENT PRIMARY KEY, medicine_id INT NOT NULL,
  batch_number VARCHAR(40), mfg_date DATE, expiry_date DATE, quantity INT, purchase_price DECIMAL(10,2),
  FOREIGN KEY (medicine_id) REFERENCES medicines(medicine_id));
CREATE TABLE sales (id INT AUTO_INCREMENT PRIMARY KEY, sale_date DATE, medicine_id INT, batch_id INT,
  quantity INT, unit_price DECIMAL(10,2),
  FOREIGN KEY (batch_id) REFERENCES batches(batch_id), INDEX (sale_date));
