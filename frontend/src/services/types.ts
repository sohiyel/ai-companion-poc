export interface ChatRequest {
  message: string;
  user_id: string;
  conversation_id?: string;
  context?: Record<string, unknown>;
}

export interface ChatResponse {
  response: string;
  selected_agent: string;
  routing_confidence: number;
  conversation_id: string;
  conversation_history: Array<{ role: string; content: string }>;
  processing_time_ms: number;
  metadata: Record<string, unknown>;
}

export interface UserFact {
  type: string;
  category: string;
  key: string;
  value: string;
  confidence: number;
  last_updated: string;
  extraction_count: number;
}

export interface UserFactsResponse {
  user_id: string;
  facts: UserFact[];
  count: number;
}

export interface HealthResponse {
  status: string;
  version: string;
  services: Record<string, string>;
}

export interface Conversation {
  id: string;
  title: string | null;
  created_at: string;
  last_message_at: string;
  message_count: number;
}

export interface ConversationsResponse {
  user_id: string;
  conversations: Conversation[];
  count: number;
}

export interface ConversationMessage {
  id: number;
  role: string;
  content: string;
  timestamp: string;
  agent_name: string | null;
  routing_confidence: number | null;
}

export interface ConversationMessagesResponse {
  conversation_id: string;
  messages: ConversationMessage[];
  count: number;
}

export interface ConversationDetail {
  id: string;
  user_id: string;
  title: string | null;
  created_at: string;
  last_message_at: string;
  message_count: number;
  metadata: Record<string, unknown> | null;
}

export interface RetrievedFact {
  type: string;
  category: string;
  key: string;
  value: string;
  confidence: number;
  relevance?: number;
}

export interface RetrievedMessage {
  role: string;
  content: string;
  timestamp?: string;
  agent_name?: string;
  similarity?: number;
}

export interface RetrievedContext {
  facts?: RetrievedFact[];
  fact_count?: number;
  short_term_messages?: RetrievedMessage[];
  short_term_count?: number;
  long_term_messages?: RetrievedMessage[];
  long_term_scores?: number[];
  long_term_count?: number;
  total_context_items?: number;
  retrieval_time_ms?: number;
}