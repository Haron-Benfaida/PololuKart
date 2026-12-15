if(NOT TARGET emg_hal)
  add_library(emg_hal INTERFACE)
  target_link_libraries(emg_hal INTERFACE
    hardware_gpio
    hardware_irq
    hardware_sync
    hardware_timer
    hardware_uart
  )
  target_compile_definitions(emg_hal INTERFACE
    PICO_STACK_SIZE=0x1000
    PICO_STDIO_USB_STDOUT_TIMEOUT_US=2000
  )
endif()

target_link_libraries(${LF_MAIN_TARGET} PUBLIC emg_hal)

# uart0 for myo bridge only stdio on usb
pico_enable_stdio_usb(${LF_MAIN_TARGET} 1)
pico_enable_stdio_uart(${LF_MAIN_TARGET} 0)
