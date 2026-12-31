-- =============================================================================
-- Malicious URL Detection — MySQL Schema Reference
-- =============================================================================
-- Target database : malicious_url_detection (existing local MySQL Server)
-- Management tool : Alembic (backend/migrations/versions/0001_initial_schema.py)
--
-- IMPORTANT:
--   - Do NOT drop or recreate `malicious_url_detection`.
--   - Run `alembic upgrade head` from `backend/` to apply migrations.
-- =============================================================================

USE `malicious_url_detection`;

CREATE TABLE IF NOT EXISTS `users` (
    `id` INT NOT NULL AUTO_INCREMENT,
    `name` VARCHAR(80) NOT NULL,
    `email` VARCHAR(255) NOT NULL,
    `password_hash` VARCHAR(255) NOT NULL,
    `created_at` DATETIME NOT NULL,
    PRIMARY KEY (`id`),
    UNIQUE KEY `ix_users_email` (`email`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `scans` (
    `id` INT NOT NULL AUTO_INCREMENT,
    `user_id` INT NOT NULL,
    `url` TEXT NOT NULL,
    `predicted_class` VARCHAR(32) NOT NULL,
    `confidence` FLOAT NOT NULL,
    `probabilities` JSON NOT NULL,
    `risk_score` FLOAT NOT NULL,
    `risk_level` VARCHAR(32) NOT NULL,
    `explanation` JSON NOT NULL,
    `created_at` DATETIME NOT NULL,
    PRIMARY KEY (`id`),
    KEY `ix_scans_user_id` (`user_id`),
    KEY `idx_scans_user_created_at` (`user_id`, `created_at`),
    CONSTRAINT `fk_scans_user_id`
        FOREIGN KEY (`user_id`) REFERENCES `users` (`id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
