-- Initialize pgvector extension for AI Companion database
-- This script runs automatically when the PostgreSQL container is first created

-- Create the vector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Verify extension is installed
SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';
