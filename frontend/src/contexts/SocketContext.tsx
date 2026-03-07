import { createContext, useContext, useEffect, useState, ReactNode } from 'react'
import { io, Socket } from 'socket.io-client'
import toast from 'react-hot-toast'
import type { DashboardData } from '@/api/dashboard'

interface SocketContextType {
  socket: Socket | null
  isConnected: boolean
  dashboardData: DashboardData | null
}

export const SocketContext = createContext<SocketContextType>({
  socket: null,
  isConnected: false,
  dashboardData: null,
})

interface SocketProviderProps {
  children: ReactNode
}

export function SocketProvider({ children }: SocketProviderProps) {
  const [socket, setSocket] = useState<Socket | null>(null)
  const [isConnected, setIsConnected] = useState(false)
  const [dashboardData, setDashboardData] = useState<DashboardData | null>(null)

  useEffect(() => {
    const newSocket = io(import.meta.env.VITE_API_URL || 'http://localhost:5000', {
      transports: ['websocket', 'polling'],
      timeout: 20000,
      reconnection: true,
      reconnectionAttempts: 10,
      reconnectionDelay: 1000,
    })

    newSocket.on('connect', () => {
      console.log('✅ Connected to QSFL-CAAD backend')
      setIsConnected(true)
      toast.success('Connected to server', { id: 'socket-connect', duration: 2000 })
      // Request fresh data immediately on connect
      newSocket.emit('request_update')
    })

    newSocket.on('disconnect', (reason) => {
      console.log('❌ Disconnected:', reason)
      setIsConnected(false)
      if (reason === 'io server disconnect') {
        newSocket.connect()
      }
    })

    newSocket.on('connect_error', (error) => {
      console.warn('Socket connection error:', error.message)
      setIsConnected(false)
    })

    newSocket.on('reconnect', (attempt) => {
      console.log(`🔄 Reconnected after ${attempt} attempt(s)`)
      setIsConnected(true)
      toast.success('Reconnected to server', { id: 'socket-reconnect', duration: 2000 })
    })

    newSocket.on('reconnect_failed', () => {
      toast.error('Failed to reconnect to server')
    })

    // ─── KEY FIX: Store dashboard_update payload in shared context state ───
    newSocket.on('dashboard_update', (data: DashboardData) => {
      setDashboardData(data)
    })

    // System-level toast messages from backend
    newSocket.on('system_message', (data: { message: string; level: string }) => {
      const { message, level } = data
      switch (level) {
        case 'success': toast.success(message, { duration: 3000 }); break
        case 'warning': toast(message, { icon: '⚠️', duration: 3000 }); break
        case 'error': toast.error(message, { duration: 4000 }); break
        default: toast(message, { duration: 2500 })
      }
    })

    setSocket(newSocket)

    return () => {
      newSocket.close()
    }
  }, [])

  return (
    <SocketContext.Provider value={{ socket, isConnected, dashboardData }}>
      {children}
    </SocketContext.Provider>
  )
}

// Convenience hook
export function useSocketContext() {
  return useContext(SocketContext)
}