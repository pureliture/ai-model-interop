ALTER TABLE bridge_cost.cost_events ADD COLUMN consumer TEXT;
CREATE INDEX idx_cost_events_consumer_created_at ON bridge_cost.cost_events (consumer, created_at);
