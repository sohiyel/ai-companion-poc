import axios from 'axios';
import type {
  ChatRequest,
  ChatResponse,
  UserFactsResponse,
  HealthResponse,
  ConversationsResponse,
  ConversationDetail,
  ConversationMessagesResponse,
} from './types';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export class ApiService {
  async sendChat(request: ChatRequest): Promise<ChatResponse> {
    const response = await api.post<ChatResponse>('/chat', request);
    return response.data;
  }

  async getUserFacts(userId: string, minConfidence: number = 0.3): Promise<UserFactsResponse> {
    const response = await api.get<UserFactsResponse>(`/users/${userId}/facts`, {
      params: { min_confidence: minConfidence },
    });
    return response.data;
  }

  async getHealth(): Promise<HealthResponse> {
    const response = await api.get<HealthResponse>('/health');
    return response.data;
  }

  async triggerConfidenceDecay(): Promise<{ status: string; message: string }> {
    const response = await api.post('/admin/decay');
    return response.data;
  }

  // Conversation methods
  async getUserConversations(
    userId: string,
    limit: number = 50,
    offset: number = 0
  ): Promise<ConversationsResponse> {
    const response = await api.get<ConversationsResponse>(`/users/${userId}/conversations`, {
      params: { limit, offset },
    });
    return response.data;
  }

  async getConversation(conversationId: string): Promise<ConversationDetail> {
    const response = await api.get<ConversationDetail>(`/conversations/${conversationId}`);
    return response.data;
  }

  async getConversationMessages(
    conversationId: string,
    limit: number = 100,
    offset: number = 0
  ): Promise<ConversationMessagesResponse> {
    const response = await api.get<ConversationMessagesResponse>(
      `/conversations/${conversationId}/messages`,
      {
        params: { limit, offset },
      }
    );
    return response.data;
  }

  async updateConversationTitle(conversationId: string, title: string): Promise<{ id: string; title: string; updated: boolean }> {
    const response = await api.post(`/conversations/${conversationId}/title`, null, {
      params: { title },
    });
    return response.data;
  }

  async deleteConversation(conversationId: string): Promise<{ conversation_id: string; deleted: boolean }> {
    const response = await api.delete(`/conversations/${conversationId}`);
    return response.data;
  }
}

export const apiService = new ApiService();