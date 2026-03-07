import { useContext } from 'react'
import { SocketContext } from '@/contexts/SocketContext'

/**
 * Returns live dashboard data pushed from the backend via Socket.IO.
 * Data is shared from SocketContext — no duplicate subscriptions per component.
 */
export function useSocket(_event?: string) {
  const { socket, isConnected, dashboardData } = useContext(SocketContext)

  const emit = (eventName: string, payload?: any) => {
    if (socket) {
      socket.emit(eventName, payload)
    }
  }

  return {
    socket,
    isConnected,
    data: dashboardData,
    emit,
  }
}