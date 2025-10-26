import React, { useState, useEffect } from 'react';
import { MessageSquare, Plus, Trash2 } from 'lucide-react';
import { apiService } from '../services/api';
import type { Conversation } from '../services/types';

interface ConversationListProps {
  userId: string;
  currentConversationId: string | null;
  onConversationSelect: (conversationId: string | null) => void;
}

export const ConversationList: React.FC<ConversationListProps> = ({
  userId,
  currentConversationId,
  onConversationSelect,
}) => {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [deleteConfirm, setDeleteConfirm] = useState<string | null>(null);

  const loadConversations = async () => {
    try {
      setLoading(true);
      setError(null);
      const response = await apiService.getUserConversations(userId);
      setConversations(response.conversations);
    } catch (err) {
      console.error('Failed to load conversations:', err);
      setError('Failed to load conversations');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadConversations();
  }, [userId]);

  const handleNewConversation = () => {
    onConversationSelect(null);
  };

  const handleDeleteClick = (conversationId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setDeleteConfirm(conversationId);
  };

  const handleDeleteConfirm = async (conversationId: string) => {
    try {
      await apiService.deleteConversation(conversationId);

      // If we deleted the current conversation, start a new one
      if (conversationId === currentConversationId) {
        onConversationSelect(null);
      }

      // Reload conversations
      await loadConversations();
      setDeleteConfirm(null);
    } catch (err) {
      console.error('Failed to delete conversation:', err);
      setError('Failed to delete conversation');
      setDeleteConfirm(null);
    }
  };

  const handleDeleteCancel = () => {
    setDeleteConfirm(null);
  };

  const formatDate = (dateString: string) => {
    const date = new Date(dateString);
    const now = new Date();
    const diffMs = now.getTime() - date.getTime();
    const diffMins = Math.floor(diffMs / 60000);
    const diffHours = Math.floor(diffMs / 3600000);
    const diffDays = Math.floor(diffMs / 86400000);

    if (diffMins < 1) return 'Just now';
    if (diffMins < 60) return `${diffMins}m ago`;
    if (diffHours < 24) return `${diffHours}h ago`;
    if (diffDays < 7) return `${diffDays}d ago`;
    return date.toLocaleDateString();
  };

  return (
    <div className="h-full flex flex-col bg-white border-r">
      {/* Header */}
      <div className="p-4 border-b flex-shrink-0">
        <div className="flex items-center justify-between mb-3">
          <h2 className="text-lg font-semibold text-gray-800">Conversations</h2>
          <button
            onClick={handleNewConversation}
            className="p-2 text-blue-600 hover:bg-blue-50 rounded-md transition-colors"
            title="New Conversation"
          >
            <Plus className="h-5 w-5" />
          </button>
        </div>
        <p className="text-xs text-gray-500">{conversations.length} conversations</p>
      </div>

      {/* Conversations List */}
      <div className="flex-1 overflow-y-auto">
        {loading && (
          <div className="p-4 text-center text-gray-500">
            <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600 mx-auto"></div>
            <p className="mt-2 text-sm">Loading...</p>
          </div>
        )}

        {error && (
          <div className="p-4 text-center text-red-600">
            <p className="text-sm">{error}</p>
            <button
              onClick={loadConversations}
              className="mt-2 text-xs text-blue-600 hover:underline"
            >
              Try again
            </button>
          </div>
        )}

        {!loading && !error && conversations.length === 0 && (
          <div className="p-4 text-center text-gray-500">
            <MessageSquare className="h-12 w-12 mx-auto mb-2 text-gray-300" />
            <p className="text-sm">No conversations yet</p>
            <p className="text-xs mt-1">Start a new conversation to begin</p>
          </div>
        )}

        {!loading && !error && conversations.map((conversation) => (
          <div key={conversation.id} className="relative">
            <div
              onClick={() => onConversationSelect(conversation.id)}
              className={`p-3 border-b cursor-pointer transition-colors group hover:bg-gray-50 ${
                conversation.id === currentConversationId ? 'bg-blue-50 border-l-4 border-l-blue-600' : ''
              }`}
            >
              <div className="flex items-start justify-between">
                <div className="flex-1 min-w-0">
                  <h3 className="text-sm font-medium text-gray-900 truncate">
                    {conversation.title || 'Untitled Conversation'}
                  </h3>
                  <div className="flex items-center mt-1 text-xs text-gray-500">
                    <span>{conversation.message_count} messages</span>
                    <span className="mx-1">•</span>
                    <span>{formatDate(conversation.last_message_at)}</span>
                  </div>
                </div>
                <button
                  onClick={(e) => handleDeleteClick(conversation.id, e)}
                  className="ml-2 p-1 text-gray-400 hover:text-red-600 opacity-0 group-hover:opacity-100 transition-opacity"
                  title="Delete conversation"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>
            </div>

            {/* Delete Confirmation Modal */}
            {deleteConfirm === conversation.id && (
              <div className="absolute inset-0 bg-white border-2 border-red-500 z-10 p-3 flex flex-col justify-between shadow-lg">
                <div>
                  <p className="text-sm font-medium text-gray-900 mb-2">Delete conversation?</p>
                  <p className="text-xs text-gray-600">This action cannot be undone.</p>
                </div>
                <div className="flex gap-2 mt-3">
                  <button
                    onClick={() => handleDeleteConfirm(conversation.id)}
                    className="flex-1 px-3 py-1.5 bg-red-600 text-white text-xs rounded hover:bg-red-700 transition-colors"
                  >
                    Delete
                  </button>
                  <button
                    onClick={handleDeleteCancel}
                    className="flex-1 px-3 py-1.5 bg-gray-200 text-gray-800 text-xs rounded hover:bg-gray-300 transition-colors"
                  >
                    Cancel
                  </button>
                </div>
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  );
};
